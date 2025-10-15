#!/usr/bin/env python3
"""
Batch rPPG Feature Extraction and Dataset Creation

This script performs Steps 1, 2, and 3:
1. Batch extract rPPG features from all videos in train/genuine, train/attack, test/genuine, test/attack
2. Create training dataset (combine genuine + attack features with labels)
3. Create test dataset (combine genuine + attack features with labels)

Usage:
    python create_dataset.py --dataset_path "C:\Users\Rahul\Desktop\MinorDatset\4593128\Data"
"""

import os
import numpy as np
import argparse
from pathlib import Path
from extract_rppg import RADIANTrPPGExtractor
import time
from typing import List, Tuple


class DatasetCreator:
    """
    Creates rPPG datasets from video directories.
    """
    
    def __init__(self, dataset_path: str, output_dir: str = "datasets"):
        """
        Initialize dataset creator.
        
        Args:
            dataset_path: Path to dataset root directory
            output_dir: Directory to save extracted features and datasets
        """
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize rPPG extractor
        self.extractor = RADIANTrPPGExtractor()
        
        # Define dataset structure
        self.dataset_structure = {
            'train': {
                'genuine': self.dataset_path / 'train' / 'genuine',
                'attack': self.dataset_path / 'train' / 'attack'
            },
            'test': {
                'genuine': self.dataset_path / 'test' / 'genuine',
                'attack': self.dataset_path / 'test' / 'attack'
            }
        }
        
        # Labels
        self.labels = {'genuine': 0, 'attack': 1}
    
    def find_video_files(self, directory: Path) -> List[Path]:
        """
        Find all video files in a directory.
        
        Args:
            directory: Directory to search
            
        Returns:
            List of video file paths
        """
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        video_files = []
        
        if directory.exists():
            for file_path in directory.rglob('*'):
                if file_path.suffix.lower() in video_extensions:
                    video_files.append(file_path)
        
        return sorted(video_files)
    
    def extract_features_from_video(self, video_path: Path, output_name: str) -> bool:
        """
        Extract rPPG features from a single video.
        
        Args:
            video_path: Path to video file
            output_name: Name for output file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            print(f"Processing: {video_path.name}")
            features = self.extractor.extract_rppg(str(video_path))
            
            # Save features
            output_path = self.output_dir / f"{output_name}.npy"
            np.save(output_path, features)
            
            print(f"✅ Saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error processing {video_path.name}: {e}")
            return False
    
    def extract_all_features(self) -> dict:
        """
        Extract features from all videos in the dataset.
        
        Returns:
            Dictionary with extraction results
        """
        print("=" * 60)
        print("STEP 1: BATCH FEATURE EXTRACTION")
        print("=" * 60)
        
        results = {
            'train': {'genuine': [], 'attack': []},
            'test': {'genuine': [], 'attack': []}
        }
        
        total_videos = 0
        successful_extractions = 0
        
        for split in ['train', 'test']:
            for class_type in ['genuine', 'attack']:
                directory = self.dataset_structure[split][class_type]
                video_files = self.find_video_files(directory)
                
                print(f"\n📁 Processing {split}/{class_type}: {len(video_files)} videos")
                
                for i, video_path in enumerate(video_files):
                    total_videos += 1
                    output_name = f"{split}_{class_type}_{i:04d}"
                    
                    if self.extract_features_from_video(video_path, output_name):
                        successful_extractions += 1
                        results[split][class_type].append(output_name)
                    
                    # Progress indicator
                    if (i + 1) % 10 == 0:
                        print(f"   Progress: {i + 1}/{len(video_files)} videos processed")
        
        print(f"\n📊 Extraction Summary:")
        print(f"   Total videos: {total_videos}")
        print(f"   Successful: {successful_extractions}")
        print(f"   Failed: {total_videos - successful_extractions}")
        
        return results
    
    def create_training_dataset(self, extraction_results: dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create training dataset by combining genuine and attack features.
        
        Args:
            extraction_results: Results from feature extraction
            
        Returns:
            Tuple of (features, labels)
        """
        print("\n" + "=" * 60)
        print("STEP 2: CREATE TRAINING DATASET")
        print("=" * 60)
        
        train_features = []
        train_labels = []
        
        # Load genuine features
        print("📥 Loading genuine features...")
        genuine_count = 0
        for feature_name in extraction_results['train']['genuine']:
            feature_path = self.output_dir / f"{feature_name}.npy"
            if feature_path.exists():
                features = np.load(feature_path)
                train_features.append(features)
                train_labels.append(self.labels['genuine'])
                genuine_count += 1
        
        # Load attack features
        print("📥 Loading attack features...")
        attack_count = 0
        for feature_name in extraction_results['train']['attack']:
            feature_path = self.output_dir / f"{feature_name}.npy"
            if feature_path.exists():
                features = np.load(feature_path)
                train_features.append(features)
                train_labels.append(self.labels['attack'])
                attack_count += 1
        
        # Convert to numpy arrays
        train_features = np.array(train_features)
        train_labels = np.array(train_labels)
        
        print(f"✅ Training dataset created:")
        print(f"   Genuine samples: {genuine_count}")
        print(f"   Attack samples: {attack_count}")
        print(f"   Total samples: {len(train_features)}")
        print(f"   Feature shape: {train_features.shape}")
        print(f"   Labels shape: {train_labels.shape}")
        
        # Save training dataset
        np.save(self.output_dir / "train_features.npy", train_features)
        np.save(self.output_dir / "train_labels.npy", train_labels)
        
        print(f"💾 Saved: train_features.npy, train_labels.npy")
        
        return train_features, train_labels
    
    def create_test_dataset(self, extraction_results: dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create test dataset by combining genuine and attack features.
        
        Args:
            extraction_results: Results from feature extraction
            
        Returns:
            Tuple of (features, labels)
        """
        print("\n" + "=" * 60)
        print("STEP 3: CREATE TEST DATASET")
        print("=" * 60)
        
        test_features = []
        test_labels = []
        
        # Load genuine features
        print("📥 Loading genuine features...")
        genuine_count = 0
        for feature_name in extraction_results['test']['genuine']:
            feature_path = self.output_dir / f"{feature_name}.npy"
            if feature_path.exists():
                features = np.load(feature_path)
                test_features.append(features)
                test_labels.append(self.labels['genuine'])
                genuine_count += 1
        
        # Load attack features
        print("📥 Loading attack features...")
        attack_count = 0
        for feature_name in extraction_results['test']['attack']:
            feature_path = self.output_dir / f"{feature_name}.npy"
            if feature_path.exists():
                features = np.load(feature_path)
                test_features.append(feature_path)
                test_labels.append(self.labels['attack'])
                attack_count += 1
        
        # Convert to numpy arrays
        test_features = np.array(test_features)
        test_labels = np.array(test_labels)
        
        print(f"✅ Test dataset created:")
        print(f"   Genuine samples: {genuine_count}")
        print(f"   Attack samples: {attack_count}")
        print(f"   Total samples: {len(test_features)}")
        print(f"   Feature shape: {test_features.shape}")
        print(f"   Labels shape: {test_labels.shape}")
        
        # Save test dataset
        np.save(self.output_dir / "test_features.npy", test_features)
        np.save(self.output_dir / "test_labels.npy", test_labels)
        
        print(f"💾 Saved: test_features.npy, test_labels.npy")
        
        return test_features, test_labels
    
    def analyze_datasets(self, train_features: np.ndarray, train_labels: np.ndarray,
                        test_features: np.ndarray, test_labels: np.ndarray):
        """
        Analyze the created datasets.
        
        Args:
            train_features: Training features
            train_labels: Training labels
            test_features: Test features
            test_labels: Test labels
        """
        print("\n" + "=" * 60)
        print("DATASET ANALYSIS")
        print("=" * 60)
        
        # Training dataset analysis
        print("📊 Training Dataset:")
        print(f"   Shape: {train_features.shape}")
        print(f"   Genuine samples: {np.sum(train_labels == 0)}")
        print(f"   Attack samples: {np.sum(train_labels == 1)}")
        print(f"   Feature mean: {np.mean(train_features):.6f}")
        print(f"   Feature std: {np.std(train_features):.6f}")
        
        # Test dataset analysis
        print("\n📊 Test Dataset:")
        print(f"   Shape: {test_features.shape}")
        print(f"   Genuine samples: {np.sum(test_labels == 0)}")
        print(f"   Attack samples: {np.sum(test_labels == 1)}")
        print(f"   Feature mean: {np.mean(test_features):.6f}")
        print(f"   Feature std: {np.std(test_features):.6f}")
        
        # Class balance
        print("\n⚖️ Class Balance:")
        train_genuine_ratio = np.sum(train_labels == 0) / len(train_labels)
        train_attack_ratio = np.sum(train_labels == 1) / len(train_labels)
        test_genuine_ratio = np.sum(test_labels == 0) / len(test_labels)
        test_attack_ratio = np.sum(test_labels == 1) / len(test_labels)
        
        print(f"   Train - Genuine: {train_genuine_ratio:.2%}, Attack: {train_attack_ratio:.2%}")
        print(f"   Test - Genuine: {test_genuine_ratio:.2%}, Attack: {test_attack_ratio:.2%}")
    
    def run_full_pipeline(self):
        """
        Run the complete dataset creation pipeline.
        """
        start_time = time.time()
        
        print("🚀 Starting rPPG Dataset Creation Pipeline")
        print(f"📁 Dataset path: {self.dataset_path}")
        print(f"💾 Output directory: {self.output_dir}")
        
        # Step 1: Extract all features
        extraction_results = self.extract_all_features()
        
        # Step 2: Create training dataset
        train_features, train_labels = self.create_training_dataset(extraction_results)
        
        # Step 3: Create test dataset
        test_features, test_labels = self.create_test_dataset(extraction_results)
        
        # Analyze datasets
        self.analyze_datasets(train_features, train_labels, test_features, test_labels)
        
        # Summary
        end_time = time.time()
        total_time = end_time - start_time
        
        print("\n" + "=" * 60)
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"⏱️ Total time: {total_time:.2f} seconds")
        print(f"📁 Output directory: {self.output_dir}")
        print("\n📋 Generated Files:")
        print("   - Individual feature files: train_*_*.npy, test_*_*.npy")
        print("   - train_features.npy: Combined training features")
        print("   - train_labels.npy: Training labels (0=genuine, 1=attack)")
        print("   - test_features.npy: Combined test features")
        print("   - test_labels.npy: Test labels (0=genuine, 1=attack)")
        print("\n🚀 Ready for SNN training!")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description='Create rPPG datasets from video directories')
    parser.add_argument('--dataset_path', required=True, 
                       help='Path to dataset root directory (should contain train/genuine, train/attack, test/genuine, test/attack)')
    parser.add_argument('--output_dir', default='datasets',
                       help='Output directory for extracted features and datasets')
    
    args = parser.parse_args()
    
    # Check if dataset path exists
    if not os.path.exists(args.dataset_path):
        print(f"❌ Dataset path not found: {args.dataset_path}")
        return
    
    # Create dataset creator and run pipeline
    creator = DatasetCreator(args.dataset_path, args.output_dir)
    creator.run_full_pipeline()


if __name__ == "__main__":
    # Example usage
    dataset_path = r"C:\Users\Rahul\Desktop\MinorDatset\4593128\Data"
    
    if os.path.exists(dataset_path):
        print("🚀 Running dataset creation pipeline...")
        creator = DatasetCreator(dataset_path, "datasets")
        creator.run_full_pipeline()
    else:
        print("❌ Dataset path not found. Please update the dataset_path variable in the script.")
        print("Usage: python create_dataset.py --dataset_path 'your_dataset_path'")
