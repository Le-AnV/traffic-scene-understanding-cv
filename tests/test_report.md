# Traffic Scene Understanding - Test Report

**Execution Date:** `2026-07-17 00:17`  
**Platform:** Ubuntu 22.04 (CPU)  
**Device:** CPU (CUDA Not Available)

---

# Test Summary

| Test Category      | Status    |
| ------------------ | --------- |
| Functional Tests   | ✅ Passed |
| Performance Tests  | ✅ Passed |
| Memory Usage Tests | ✅ Passed |

**Overall Result:** **3/3 test categories passed successfully.**

---

# 1. Functional Tests (Input Validation & Basic Features)

## Objective

Verify that the system correctly validates user inputs before performing inference.

## Test Cases

| Test Case                                                      | Result    |
| -------------------------------------------------------------- | --------- |
| Supported image formats (.jpg, .png, .bmp, .jpeg, .tif, .tiff) | ✅ Passed |
| Reject unsupported video formats (.mp4)                        | ✅ Passed |
| Reject unsupported document formats (.txt, .doc)               | ✅ Passed |
| Reject corrupted image                                         | ✅ Passed |
| Reject empty file                                              | ✅ Passed |
| Handle missing file (FileNotFoundError)                        | ✅ Passed |

## Supported Image Formats

- `.bmp`
- `.jpeg`
- `.jpg`
- `.png`
- `.tif`
- `.tiff`

## Unsupported Formats Tested

- `.mp4`
- `.txt`
- `.doc`

## Functional Test Result

All input validation tests passed successfully. The application correctly accepted supported image formats and rejected unsupported, corrupted, empty, or missing files before inference.

---

# 2. Performance Tests (End-to-End Latency)

## Objective

Measure the end-to-end inference latency of the complete Scene Understanding pipeline.

## Test Configuration

| Item       | Value                                    |
| ---------- | ---------------------------------------- |
| Device     | CPU                                      |
| Test Image | leverkusen_000024_000019_leftImg8bit.png |
| Output     | Segmentation, Depth, Fusion              |

## Performance Result

| Metric             |      Value |
| ------------------ | ---------: |
| End-to-End Latency | **7.04 s** |

Generated outputs:

- ✅ Segmentation
- ✅ Depth Estimation
- ✅ Fusion Result

## Performance Summary

The complete inference pipeline required **7.04 seconds** to process a single image on CPU while successfully generating all expected outputs.

---

# 3. Memory Usage Tests

## Objective

Measure RAM consumption during one complete inference.

## System Information

| Item          |              Value |
| ------------- | -----------------: |
| Total RAM     |            7.13 GB |
| Available RAM |            2.61 GB |
| Used RAM      |            4.52 GB |
| Memory Usage  |              63.4% |
| GPU           | CUDA Not Available |

---

## Memory Measurement

| Metric          |      Value |
| --------------- | ---------: |
| Initial Memory  |  451.84 MB |
| Final Memory    | 1216.21 MB |
| Peak Memory     | 1216.21 MB |
| Memory Increase |  764.37 MB |

## Memory Summary

The application consumed approximately **764 MB** of additional RAM during inference, reaching a peak memory usage of approximately **1.22 GB**.

---

# Overall Evaluation

| Category         | Result    | Remarks                                                                             |
| ---------------- | --------- | ----------------------------------------------------------------------------------- |
| Functional Test  | ✅ Passed | Input validation and error handling function correctly.                             |
| Performance Test | ✅ Passed | Average inference latency is approximately **7 seconds** on CPU.                    |
| Memory Test      | ✅ Passed | Peak memory usage is approximately **1.22 GB**, with no abnormal behavior observed. |

---

# Conclusion

The Traffic Scene Understanding system successfully passed all three essential testing categories.

- ✅ Functional requirements were satisfied.
- ✅ The complete inference pipeline executed successfully.
- ✅ End-to-end latency was approximately **7.04 seconds** on CPU.
- ✅ Peak memory consumption was approximately **1.22 GB**.
- ✅ All expected outputs (Segmentation, Depth Estimation, and Fusion) were generated successfully.

**Final Result:** **PASS (3/3 Test Categories)**
