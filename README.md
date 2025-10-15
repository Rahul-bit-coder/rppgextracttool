# RADIANT rPPG Signal Extraction

This module extracts rPPG (remote Photoplethysmography) signals from face videos following the RADIANT pipeline described in "RADIANT: Better rPPG Estimation Using Signal Embeddings and Transformer (WACV 2023)".

## Features

The implementation includes the core rPPG signal generation stages from RADIANT:

1. **ROI Extraction** - Detects facial landmarks using MediaPipe and selects cheek regions (avoiding eyes and forehead)
2. **Signal Extraction** - Computes mean RGB values over each ROI patch per frame
3. **Bandpass Filtering** - Applies 4th-order Butterworth bandpass filter (0.7-4.2 Hz)
4. **Chrominance Projection** - Projects RGB signals to chrominance space (De Haan & Jeanne, 2013)
5. **Temporal Detrending** - Removes illumination trends using detrending filter
6. **Output Feature Vector** - Concatenates final temporal rPPG signals into a single feature vector

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. MediaPipe should install automatically with pip, but if you encounter issues, you may need to install additional system dependencies:
```bash
# On Ubuntu/Debian
sudo apt-get install build-essential

# On macOS
brew install cmake
```

## Usage

### Command Line

```bash
# Basic usage
python extract_rppg.py input_video.mp4

# Specify output file
python extract_rppg.py input_video.mp4 --output features.npy

# Custom parameters
python extract_rppg.py input_video.mp4 --fps 25 --patch_size 40 --low_freq 0.8 --high_freq 4.0
```

### Python API

```python
from extract_rppg import RADIANTrPPGExtractor

# Initialize extractor
extractor = RADIANTrPPGExtractor(
    patch_size=30,
    fps=30.0,
    low_freq=0.7,
    high_freq=4.2
)

# Extract rPPG features
feature_vector = extractor.extract_rppg("input_video.mp4")

# Save results
import numpy as np
np.save("rppg_features.npy", feature_vector)
```

## Parameters

- `patch_size` (int): Size of ROI patches around landmarks (default: 30)
- `fps` (float): Video frame rate (default: 30.0)
- `low_freq` (float): Low frequency cutoff for bandpass filter in Hz (default: 0.7)
- `high_freq` (float): High frequency cutoff for bandpass filter in Hz (default: 4.2)
- `filter_order` (int): Order of Butterworth filter (default: 4)
- `detrend_lambda` (float): Smoothing parameter for detrending (default: 10.0)

## Output

The module outputs a normalized feature vector containing the extracted rPPG signals. The vector can be saved as:
- NumPy array (`.npy` format) - recommended for further processing
- CSV file (`.csv` format) - for compatibility with other tools

## Testing

Run the test suite to verify the installation:

```bash
python test_extract_rppg.py
```

Test with your own video:
```bash
python test_extract_rppg.py your_video.mp4
```

## Integration with SNN Pipeline

The extracted feature vectors are designed to be easily integrated into Spiking Neural Network (SNN) training pipelines:

```python
# Load extracted features
features = np.load("rppg_features.npy")

# Use in your SNN model
# features shape: (num_rois * num_frames,)
# Normalized and ready for neural network input
```

## Technical Details

### ROI Selection
The implementation uses MediaPipe-style landmark indices to select cheek regions:
- Left cheek landmarks: 36, 47, 50, 100, 101, 116, 117, 118, 119, 123, 126, 147, 187, 203, 205, 206, 207, 216
- Right cheek landmarks: 266, 280, 329, 330, 346, 347, 348, 355, 371, 411, 423, 425, 426, 427, 436

### Signal Processing Pipeline
1. **RGB Signal Extraction**: Mean RGB values computed over fixed-size patches around each landmark
2. **Bandpass Filtering**: 4th-order Butterworth filter with 0.7-4.2 Hz passband
3. **Chrominance Projection**: CHROM method implementation following De Haan & Jeanne (2013)
4. **Temporal Detrending**: Removes low-frequency illumination trends using sparse matrix operations
5. **Feature Vector Generation**: Concatenates all ROI signals and normalizes the result

### Performance
- CPU-only implementation for maximum compatibility
- Optimized for batch processing of video datasets
- Memory-efficient processing of long video sequences

## Dependencies

- OpenCV (cv2) - Video processing and frame extraction
- NumPy - Numerical computations
- SciPy - Signal processing and filtering
- MediaPipe - Face detection and landmark detection

## License

This implementation is based on the RADIANT paper and pyVHR framework. Please cite the original papers if you use this code in your research.

## References

1. RADIANT: Better rPPG Estimation Using Signal Embeddings and Transformer (WACV 2023)
2. De Haan, G., & Jeanne, V. (2013). Robust pulse rate from chrominance-based rPPG. IEEE Transactions on Biomedical Engineering, 60(10), 2878-2886.
3. pyVHR: A Python framework for remote photoplethysmography