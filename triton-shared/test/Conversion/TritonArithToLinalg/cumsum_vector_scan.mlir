// RUN: env TRITON_SHARED_ENABLE_ACL_OPT=0 triton-shared-opt --triton-arith-to-linalg %s | FileCheck %s --check-prefixes=OFF,COMMON
// RUN: env TRITON_SHARED_ENABLE_ACL_OPT=1 triton-shared-opt --triton-arith-to-linalg %s | FileCheck %s --check-prefixes=ON,COMMON
// RUN: env -u TRITON_SHARED_ENABLE_ACL_OPT triton-shared-opt --triton-arith-to-linalg %s | FileCheck %s --check-prefixes=ON,COMMON
// RUN: env TRITON_SHARED_ENABLE_ACL_OPT=00 triton-shared-opt --triton-arith-to-linalg %s | FileCheck %s --check-prefixes=ON,COMMON
// RUN: env TRITON_SHARED_ENABLE_ACL_OPT=0 triton-shared-opt --triton-to-linalg-experimental %s | FileCheck %s --check-prefixes=OFF,COMMON
// RUN: env TRITON_SHARED_ENABLE_ACL_OPT=1 triton-shared-opt --triton-to-linalg-experimental %s | FileCheck %s --check-prefixes=ON,COMMON
// RUN: env -u TRITON_SHARED_ENABLE_ACL_OPT triton-shared-opt --triton-to-linalg-experimental %s | FileCheck %s --check-prefixes=ON,COMMON

// Only a bounded one-dimensional forward FP32 add scan uses the vector path.
// Every other combiner, direction, rank or element type keeps the scalar path.
module {
  // COMMON-LABEL: func.func @forward_f32(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-DAG: %[[ACTIVE1:.*]] = arith.constant dense<[false, true, true, true, true, true, true, true]> : vector<8xi1>
  // ON-DAG: %[[ACTIVE2:.*]] = arith.constant dense<[false, false, true, true, true, true, true, true]> : vector<8xi1>
  // ON-DAG: %[[ACTIVE4:.*]] = arith.constant dense<[false, false, false, false, true, true, true, true]> : vector<8xi1>
  // ON: %[[PREFIX0:.*]] = vector.transfer_read
  // ON: %[[SHIFT1:.*]] = vector.shuffle %{{.*}}, %[[PREFIX0]] [0, 8, 9, 10, 11, 12, 13, 14]
  // ON: %[[SUM1:.*]] = arith.addf %[[PREFIX0]], %[[SHIFT1]] : vector<8xf32>
  // ON: %[[PREFIX1:.*]] = arith.select %[[ACTIVE1]], %[[SUM1]], %[[PREFIX0]]
  // ON: %[[SHIFT2:.*]] = vector.shuffle %{{.*}}, %[[PREFIX1]] [0, 1, 8, 9, 10, 11, 12, 13]
  // ON: %[[SUM2:.*]] = arith.addf %[[PREFIX1]], %[[SHIFT2]] : vector<8xf32>
  // ON: %[[PREFIX2:.*]] = arith.select %[[ACTIVE2]], %[[SUM2]], %[[PREFIX1]]
  // ON: %[[SHIFT4:.*]] = vector.shuffle %{{.*}}, %[[PREFIX2]] [0, 1, 2, 3, 8, 9, 10, 11]
  // ON: %[[SUM4:.*]] = arith.addf %[[PREFIX2]], %[[SHIFT4]] : vector<8xf32>
  // ON: %[[PREFIX4:.*]] = arith.select %[[ACTIVE4]], %[[SUM4]], %[[PREFIX2]]
  // ON: vector.transfer_write %[[PREFIX4]]
  // ON: return
  tt.func public @forward_f32(%input: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<8xf32>) -> tensor<8xf32>
    tt.return %0 : tensor<8xf32>
  }

  // COMMON-LABEL: func.func @single_lane(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: memref.store
  // OFF: return
  // ON: return %arg0 : tensor<1xf32>
  tt.func public @single_lane(%input: tensor<1xf32>) -> tensor<1xf32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<1xf32>) -> tensor<1xf32>
    tt.return %0 : tensor<1xf32>
  }

  // COMMON-LABEL: func.func @maximum_width(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON: vector.transfer_read
  // ON: vector.shuffle
  // ON: arith.addf
  // ON: arith.select
  // ON: vector.transfer_write
  // ON: return
  tt.func public @maximum_width(%input: tensor<16384xf32>) -> tensor<16384xf32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<16384xf32>) -> tensor<16384xf32>
    tt.return %0 : tensor<16384xf32>
  }

  // COMMON-LABEL: func.func @reverse_f32(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-NOT: vector.transfer_read
  // ON: memref.alloc
  // ON: scf.for
  // ON: return
  tt.func public @reverse_f32(%input: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<8xf32>) -> tensor<8xf32>
    tt.return %0 : tensor<8xf32>
  }

  // COMMON-LABEL: func.func @forward_i32(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-NOT: vector.transfer_read
  // ON: memref.alloc
  // ON: scf.for
  // ON: return
  tt.func public @forward_i32(%input: tensor<8xi32>) -> tensor<8xi32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: i32, %rhs: i32):
      %sum = arith.addi %lhs, %rhs : i32
      tt.scan.return %sum : i32
    }) : (tensor<8xi32>) -> tensor<8xi32>
    tt.return %0 : tensor<8xi32>
  }

  // COMMON-LABEL: func.func @forward_f16(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-NOT: vector.transfer_read
  // ON: memref.alloc
  // ON: scf.for
  // ON: return
  tt.func public @forward_f16(%input: tensor<8xf16>) -> tensor<8xf16> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: f16, %rhs: f16):
      %sum = arith.addf %lhs, %rhs : f16
      tt.scan.return %sum : f16
    }) : (tensor<8xf16>) -> tensor<8xf16>
    tt.return %0 : tensor<8xf16>
  }

  // COMMON-LABEL: func.func @forward_max(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-NOT: vector.transfer_read
  // ON: memref.alloc
  // ON: scf.for
  // ON: return
  tt.func public @forward_max(%input: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.maximumf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<8xf32>) -> tensor<8xf32>
    tt.return %0 : tensor<8xf32>
  }

  // COMMON-LABEL: func.func @rank_two(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-NOT: vector.transfer_read
  // ON: memref.alloc
  // ON: scf.for
  // ON: return
  tt.func public @rank_two(%input: tensor<2x8xf32>) -> tensor<2x8xf32> {
    %0 = "tt.scan"(%input) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<2x8xf32>) -> tensor<2x8xf32>
    tt.return %0 : tensor<2x8xf32>
  }

  // COMMON-LABEL: func.func @too_wide(
  // OFF-NOT: vector.transfer_read
  // OFF: memref.alloc
  // OFF: scf.for
  // OFF: return
  // ON-NOT: vector.transfer_read
  // ON: memref.alloc
  // ON: scf.for
  // ON: return
  tt.func public @too_wide(%input: tensor<32768xf32>) -> tensor<32768xf32> {
    %0 = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<32768xf32>) -> tensor<32768xf32>
    tt.return %0 : tensor<32768xf32>
  }

  // COMMON-LABEL: func.func @tuple_scan(
  // COMMON-NOT: vector.transfer_read
  // COMMON: memref.alloc
  // COMMON: scf.for
  // COMMON: return
  tt.func public @tuple_scan(%a: tensor<8xf32>, %b: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
    %0:2 = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: f32, %b0: f32, %a1: f32, %b1: f32):
      %a2 = arith.addf %a0, %a1 : f32
      %b2 = arith.addf %b0, %b1 : f32
      tt.scan.return %a2, %b2 : f32, f32
    }) : (tensor<8xf32>, tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>)
    tt.return %0#0, %0#1 : tensor<8xf32>, tensor<8xf32>
  }
}
