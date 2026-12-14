/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <ranges>

#include <rapidsmpf/streaming/core/spillable_messages.hpp>

namespace rapidsmpf::streaming {

SpillableMessages::MessageId SpillableMessages::insert(Message&& message) {
    return insert(std::move(message), default_reservation_context_);
}

SpillableMessages::MessageId SpillableMessages::insert(
    Message&& message, ReservationContext reservation_context
) {
    std::lock_guard<std::mutex> lock(global_mutex_);
    content_descriptions_.insert({counter_, message.content_description()});
    items_.insert(
        {counter_, std::make_shared<Item>(std::move(message), reservation_context)}
    );
    return counter_++;
}

Message SpillableMessages::extract(MessageId mid) {
    std::unique_lock global_lock(global_mutex_);
    std::shared_ptr<Item> item = extract_item(items_, mid).second;
    content_descriptions_.erase(mid);
    global_lock.unlock();

    // If the item is being spilled, we block here until the spilling is done.
    std::unique_lock item_lock(item->mutex);
    if (item->spill_error) {
        std::rethrow_exception(item->spill_error);
    }
    return std::exchange(item->message, std::nullopt).value();
}

void SpillableMessages::discard(MessageId mid) noexcept {
    std::unique_lock global_lock(global_mutex_);
    auto node = items_.extract(mid);
    content_descriptions_.erase(mid);
    global_lock.unlock();

    if (node) {
        auto& item = node.mapped();
        std::unique_lock item_lock(item->mutex);
        // A spill or copy may already hold this item. Taking the payload out leaves
        // them an empty message, and it is destroyed below, after the locks are released.
        auto doomed = std::exchange(item->message, std::nullopt);
        item_lock.unlock();
    }
}

Message SpillableMessages::copy(MessageId mid, MemoryReservation& reservation) {
    // Find item, if it exist.
    std::unique_lock global_lock(global_mutex_);
    auto item_it = items_.find(mid);
    RAPIDSMPF_EXPECTS(
        item_it != items_.end(),
        "message not found " + std::to_string(mid),
        std::out_of_range
    );
    std::shared_ptr<Item> item = item_it->second;
    global_lock.unlock();

    // Acquire the item's lock and verify that it still holds a message,
    // since it may have been extracted while the global lock was released.
    std::unique_lock item_lock(item->mutex);
    RAPIDSMPF_EXPECTS(
        item->message.has_value(),
        "message not found " + std::to_string(mid),
        std::out_of_range
    );
    if (item->spill_error) {
        std::rethrow_exception(item->spill_error);
    }
    return item->message->copy(reservation);
}

std::size_t SpillableMessages::spill(
    MessageId mid, BufferResource* br, SpillRecorder const& recorder, MemoryType mem_type
) const {
    // Find item, if it exist.
    std::unique_lock global_lock(global_mutex_);
    auto item_it = items_.find(mid);
    if (item_it == items_.end()) {
        return 0;
    }
    std::shared_ptr<Item> item = item_it->second;
    global_lock.unlock();

    // Acquire the item's lock and verify that it still holds a message,
    // since it may have been extracted while the global lock was released.
    std::unique_lock item_lock(item->mutex, std::try_to_lock);
    if (!item_lock.owns_lock()) {
        return 0;
    }
    if (!item->message.has_value() || item->spill_error) {
        return 0;
    }

    // Ensure the item still contains something to spill.
    auto& msg = item->message.value();
    auto const old_cd = msg.content_description();
    if (!old_cd.spillable() || old_cd.content_size(mem_type) == 0) {
        return 0;
    }

    // Spill item in-place.
    auto res = br->try_reserve(
        msg.copy_cost(), preference_lt(mem_type, MEMORY_TYPES), item->reservation_context
    );
    if (!res) {
        return 0;  // No target has room, leave the message where it is.
    }
    auto const start = std::chrono::steady_clock::now();
    ContentDescription new_cd;
    try {
        item->message = msg.move(*res);
        new_cd = item->message.value().content_description();
    } catch (...) {
        if (!msg.empty()) {
            throw;  // Failed before the move started, the message is intact.
        }
        // `Message::move()` has reset the message, so its payload is lost. Record the
        // error for `extract()` and `copy()`, and describe the message as empty so that
        // it is not picked for spilling again.
        item->spill_error = std::current_exception();
        item_lock.unlock();
        std::scoped_lock lock(global_lock);
        if (auto it = content_descriptions_.find(mid); it != content_descriptions_.end())
        {
            it->second = ContentDescription{};
        }
        throw;
    }
    // Sampled before unlocking, after which the moved message can be extracted.
    auto const end = std::chrono::steady_clock::now();
    item_lock.unlock();

    // A move can release several source memory types at once, e.g. device and host
    // content both going to disk, and its packed size may differ from the source size,
    // so record what each other memory type gave up.
    for (auto const source : MEMORY_TYPES) {
        if (source != res->mem_type()
            && old_cd.content_size(source) > new_cd.content_size(source))
        {
            recorder.record({
                .owner = item->reservation_context,
                .source_type = source,
                .destination_type = res->mem_type(),
                .bytes = old_cd.content_size(source) - new_cd.content_size(source),
                .start = start,
                .end = end,
            });
        }
    }

    // Update the content descriptions only if `mid` still exists.
    // This handles the case where it may have been extracted while the item lock
    // was released and simultaneously `extract` acquired global/item locks and
    // released the item.
    std::scoped_lock lock(global_lock);
    if (auto it = content_descriptions_.find(mid); it != content_descriptions_.end()) {
        it->second = new_cd;
    }
    return old_cd.content_size(mem_type);
}

std::size_t SpillableMessages::try_spill(
    BufferResource* br,
    std::size_t amount,
    MemoryType mem_type,
    SpillRecorder const& recorder
) const {
    // Recall that std::map is sorted by key, so iteration follows the order in which
    // messages were inserted.
    std::map<MessageId, ContentDescription> cds = get_content_descriptions();

    // Spill messages from `range` until the target amount is reached.
    auto spill_range = [&](auto&& range) {
        std::size_t total_spilled = 0;
        for (auto const& [id, cd] : range) {
            if (total_spilled >= amount) {
                break;
            }
            if (cd.spillable() && cd.content_size(mem_type) > 0) {
                total_spilled += spill(id, br, recorder, mem_type);
            }
        }
        return total_spilled;
    };
    return spill_order_ == SpillOrder::EARLIEST_FIRST
               ? spill_range(cds)
               : spill_range(cds | std::views::reverse);
}

std::map<SpillableMessages::MessageId, ContentDescription>
SpillableMessages::get_content_descriptions() const {
    std::unique_lock global_lock(global_mutex_);
    return content_descriptions_;
}

ContentDescription rapidsmpf::streaming::SpillableMessages::get_content_description(
    MessageId mid
) const {
    std::lock_guard global_lock(global_mutex_);
    auto it = content_descriptions_.find(mid);
    RAPIDSMPF_EXPECTS(
        it != content_descriptions_.end(),
        "message not found " + std::to_string(mid),
        std::out_of_range
    );
    return it->second;
}

void SpillableMessages::clear() {
    std::lock_guard global_lock(global_mutex_);
    items_.clear();
    content_descriptions_.clear();
}

}  // namespace rapidsmpf::streaming
