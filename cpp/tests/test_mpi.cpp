/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/mpi.hpp>

#include "environment.hpp"

TEST(CommunicatorAbort, MpiReservesTheAbortTag) {
    auto const& comm = GlobalEnvironment->comm_;
    int flag{0};
    int* max_tag{nullptr};
    RAPIDSMPF_MPI(MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &max_tag, &flag));
    if (flag == 0 || *max_tag > rapidsmpf::Tag::max_value()) {
        GTEST_SKIP()
            << "`MPI_TAG_UB` lies above the range of `Tag`, no `Tag` is reserved";
    }
    // The `Tag` equal to `MPI_TAG_UB` carries the abort notifications.
    rapidsmpf::Tag const reserved{
        *max_tag >> rapidsmpf::Tag::stage_id_bits,
        static_cast<rapidsmpf::StageID>(*max_tag & rapidsmpf::Tag::stage_id_mask)
    };
    ASSERT_EQ(static_cast<int>(reserved), *max_tag);
    EXPECT_THROW(
        std::ignore = comm->send(
            std::make_unique<std::vector<std::uint8_t>>(1), comm->rank(), reserved
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = comm->recv_sync_host_data(
            comm->rank(), reserved, std::make_unique<std::vector<std::uint8_t>>(1)
        ),
        std::invalid_argument
    );
    EXPECT_FALSE(comm->is_aborted());
}
