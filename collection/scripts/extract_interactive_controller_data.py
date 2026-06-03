import logging
import os
import numpy as np
import cv2
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import glob
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


class DataExporter(ABC):
    """Abstract base class for different data export strategies."""
    
    @abstractmethod
    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export data to the specified path."""
        pass


# RealSense driver returns RGB; all others (orbbec, digit) return BGR.
# cv2.imwrite expects BGR, so RealSense color images need conversion before saving.
_RGB_COLOR_KEYS = {"rsD405_color_images", "rsD435_color_images"}


class ImageExporter(DataExporter):
    """Strategy for exporting image data."""

    def _to_bgr(self, img: np.ndarray, key: str) -> np.ndarray:
        if key in _RGB_COLOR_KEYS and img.ndim == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export image arrays as PNG files."""
        if isinstance(data, np.ndarray):
            if data.ndim == 4 or (data.ndim == 3 and data.shape[-1] in [1, 3, 4]):
                for i, img in enumerate(data):
                    img_path = output_path / f"{i:05d}.png"
                    cv2.imwrite(str(img_path), self._to_bgr(img, key))
            else:
                np.save(output_path / f"{key}.npy", data)
        elif isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, np.ndarray) and item.ndim >= 2 and item.shape[-1] in [1, 3, 4]:
                    img_path = output_path / f"{i:05d}.png"
                    cv2.imwrite(str(img_path), self._to_bgr(item, key))


class NumericDataExporter(DataExporter):
    """Strategy for exporting numeric data."""
    
    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export numeric data as NPY files."""
        if isinstance(data, (np.ndarray, list)):
            np.save(output_path / f"{key}.npy", data)


class TextDataExporter(DataExporter):
    """Strategy for exporting text/scalar data."""
    
    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export text data as text files."""
        with open(output_path / f"{key}.txt", 'w') as f:
            f.write(str(data))


class ImageDisplayer:
    """Handles image display operations with filtering capabilities."""
    
    def __init__(self, grip_threshold: float = 0.9):
        self.grip_threshold = grip_threshold
    
    def display_filtered_images(self, 
                              rs1_images: Optional[np.ndarray] = None, 
                              rs2_images: Optional[np.ndarray] = None, 
                              orbbec_images: Optional[np.ndarray] = None, 
                              digit_right_frames: Optional[np.ndarray] = None,
                              digit_left_frames: Optional[np.ndarray] = None,
                              grips: Optional[np.ndarray] = None) -> None:
        """Display images where grip value is below threshold."""
        # Determine which images are available and non-empty
        available_images = [
            img for img in [rs1_images, rs2_images, orbbec_images, digit_right_frames, digit_left_frames] 
            if img is not None and len(img) > 0
        ]
        
        if not available_images:
            print("No valid image data available for display.")
            return
        
        # Use the length of the first available image array
        num_frames = len(available_images[0])
        
        # If no grip data, display all frames
        if grips is None:
            print("No grip data available. Displaying all frames.")
            grips = np.zeros(num_frames)  # Will pass grip threshold check
        
        for i in range(num_frames):
            # Check grip threshold if grip data is available
            if grips is None or i >= len(grips) or grips[i] <= self.grip_threshold:
                self._display_image_set(
                    rs1_images[i] if rs1_images is not None and i < len(rs1_images) else None,
                    rs2_images[i] if rs2_images is not None and i < len(rs2_images) else None, 
                    orbbec_images[i] if orbbec_images is not None and i < len(orbbec_images) else None,
                    digit_right_frames[i] if digit_right_frames is not None and i < len(digit_right_frames) else None,
                    digit_left_frames[i] if digit_left_frames is not None and i < len(digit_left_frames) else None,
                    i
                )
    
    def _display_image_set(self, 
                          img_rs1: Optional[np.ndarray], 
                          img_rs2: Optional[np.ndarray], 
                          img_orbbec: Optional[np.ndarray], 
                          img_digit_1: Optional[np.ndarray],
                          img_digit_2: Optional[np.ndarray],
                          index: int) -> None:
        """Display a set of images for a given index."""
        if img_rs1 is not None:
            img_rs1_rgb = cv2.cvtColor(img_rs1, cv2.COLOR_BGR2RGB)
            cv2.imshow("rs1_image", img_rs1_rgb)
            cv2.waitKey(0)
        
        if img_rs2 is not None:
            img_rs2_rgb = cv2.cvtColor(img_rs2, cv2.COLOR_BGR2RGB)
            cv2.imshow("rs2_image", img_rs2_rgb)
            cv2.waitKey(0)
        
        if img_orbbec is not None:
            cv2.imshow("orbbec_image", img_orbbec)
            cv2.waitKey(0)

        if img_digit_1 is not None:
            img_digit_1_rgb = cv2.cvtColor(img_digit_1, cv2.COLOR_BGR2RGB)
            cv2.imshow("digit_1_image", img_digit_1_rgb)
            cv2.waitKey(0)
        
        if img_digit_2 is not None:
            img_digit_2_rgb = cv2.cvtColor(img_digit_2, cv2.COLOR_BGR2RGB)
            cv2.imshow("digit_2_image", img_digit_2_rgb)
            cv2.waitKey(0)
        
        print(f"Image index: {index}")
        cv2.waitKey(0)


class DataVerifier:
    """Verifies exported data by reading it back and comparing with original."""
    
    def __init__(self, original_data, output_base):
        self.original_data = original_data
        self.output_base = output_base
        self.verification_results = {}
    
    def verify_all_exports(self) -> Dict[str, Dict[str, Any]]:
        """Verify all exported data and return detailed results."""
        print("\n=== DATA VERIFICATION ===")
        
        for key, original in self.original_data.items():
            print(f"\nVerifying: {key}")
            key_dir = self.output_base / key
            
            if not key_dir.exists():
                self.verification_results[key] = {
                    'status': 'FAILED',
                    'error': 'Export directory not found',
                    'details': None
                }
                print(f"  ❌ FAILED: Export directory not found")
                continue
            
            try:
                verification_result = self._verify_key_data(key, original, key_dir)
                self.verification_results[key] = verification_result
                
                if verification_result['status'] == 'PASSED':
                    print(f"  ✅ PASSED: {verification_result['summary']}")
                else:
                    print(f"  ❌ FAILED: {verification_result['error']}")
                    if 'details' in verification_result:
                        print(f"     Details: {verification_result['details']}")
                        
            except Exception as e:
                self.verification_results[key] = {
                    'status': 'ERROR',
                    'error': f'Verification error: {str(e)}',
                    'details': None
                }
                print(f"  ⚠️  ERROR: {str(e)}")
        
        self._print_verification_summary()
        return self.verification_results
    
    def _verify_key_data(self, key: str, original: Any, key_dir: Path) -> Dict[str, Any]:
        """Verify exported data for a specific key."""
        # Determine export type based on files in directory
        png_files = list(key_dir.glob("*.png"))
        npy_files = list(key_dir.glob("*.npy"))
        txt_files = list(key_dir.glob("*.txt"))
        
        if png_files:
            return self._verify_image_export(key, original, png_files)
        elif npy_files:
            return self._verify_numpy_export(key, original, npy_files)
        elif txt_files:
            return self._verify_text_export(key, original, txt_files)
        else:
            return {
                'status': 'FAILED',
                'error': 'No recognized export files found',
                'details': f'Found files: {list(key_dir.iterdir())}'
            }
    
    def _verify_image_export(self, key: str, original: Any, png_files: List[Path]) -> Dict[str, Any]:
        """Verify PNG image exports."""
        png_files.sort()  # Ensure consistent ordering
        
        if isinstance(original, np.ndarray):
            if original.ndim == 4:  # Multiple images (N, H, W, C)
                if len(png_files) != len(original):
                    return {
                        'status': 'FAILED',
                        'error': f'Count mismatch: {len(png_files)} files vs {len(original)} original images',
                        'details': None
                    }
                
                # Sample verification (check first, middle, last images)
                indices_to_check = [0, len(original)//2, len(original)-1] if len(original) > 2 else [0]
                mismatches = []
                
                for idx in indices_to_check:
                    if idx < len(png_files):
                        loaded_img = cv2.imread(str(png_files[idx]), cv2.IMREAD_UNCHANGED)
                        if not np.array_equal(loaded_img, original[idx]):
                            mismatches.append(f"Image {idx}")
                
                if mismatches:
                    return {
                        'status': 'FAILED',
                        'error': f'Content mismatch in images: {", ".join(mismatches)}',
                        'details': None
                    }
                
                return {
                    'status': 'PASSED',
                    'summary': f'{len(png_files)} images exported correctly',
                    'details': {
                        'file_count': len(png_files),
                        'original_shape': original.shape,
                        'sample_checks': len(indices_to_check)
                    }
                }
            
            elif original.ndim == 3:
                if original.shape[-1] in [1, 3, 4]:  # Single image (H, W, C)
                    if len(png_files) != 1:
                        return {
                            'status': 'FAILED',
                            'error': f'Expected 1 file for single image, got {len(png_files)}',
                            'details': None
                        }
                    loaded_img = cv2.imread(str(png_files[0]), cv2.IMREAD_UNCHANGED)
                    if np.array_equal(loaded_img, original):
                        return {
                            'status': 'PASSED',
                            'summary': 'Single image exported correctly',
                            'details': {'original_shape': original.shape}
                        }
                    else:
                        return {
                            'status': 'FAILED',
                            'error': 'Single image content mismatch',
                            'details': None
                        }
                else:  # Multiple grayscale images (N, H, W)
                    if len(png_files) != original.shape[0]:
                        return {
                            'status': 'FAILED',
                            'error': f'Count mismatch: {len(png_files)} files vs {original.shape[0]} images',
                            'details': None
                        }
                    
                    # Sample check
                    sample_idx = 0
                    loaded_img = cv2.imread(str(png_files[sample_idx]), cv2.IMREAD_UNCHANGED)
                    if np.array_equal(loaded_img, original[sample_idx]):
                        return {
                            'status': 'PASSED',
                            'summary': f'{len(png_files)} grayscale images exported correctly',
                            'details': {'original_shape': original.shape}
                        }
                    else:
                        return {
                            'status': 'FAILED',
                            'error': 'Grayscale image content mismatch',
                            'details': None
                        }
            
            elif original.ndim == 2:  # Single grayscale image
                if len(png_files) != 1:
                    return {
                        'status': 'FAILED',
                        'error': f'Expected 1 file for single grayscale image, got {len(png_files)}',
                        'details': None
                    }
                loaded_img = cv2.imread(str(png_files[0]), cv2.IMREAD_UNCHANGED)
                if np.array_equal(loaded_img, original):
                    return {
                        'status': 'PASSED',
                        'summary': 'Single grayscale image exported correctly',
                        'details': {'original_shape': original.shape}
                    }
                else:
                    return {
                        'status': 'FAILED',
                        'error': 'Grayscale image content mismatch',
                        'details': None
                    }
        
        return {
            'status': 'FAILED',
            'error': f'Unsupported original data type/shape for image verification: {type(original)}, {getattr(original, "shape", "N/A")}',
            'details': None
        }
    
    def _verify_numpy_export(self, key: str, original: Any, npy_files: List[Path]) -> Dict[str, Any]:
        """Verify NPY file exports."""
        if len(npy_files) == 1 and npy_files[0].name == f"{key}.npy":
            # Single .npy file export
            loaded_data = np.load(npy_files[0],allow_pickle=True)
            if isinstance(original, np.ndarray):
                if np.array_equal(loaded_data, original):
                    return {
                        'status': 'PASSED',
                        'summary': f'Numpy data exported correctly (shape: {original.shape})',
                        'details': {'original_shape': original.shape, 'loaded_shape': loaded_data.shape}
                    }
                else:
                    return {
                        'status': 'FAILED',
                        'error': 'Numpy array content mismatch',
                        'details': {
                            'original_shape': original.shape,
                            'loaded_shape': loaded_data.shape,
                            'original_dtype': original.dtype,
                            'loaded_dtype': loaded_data.dtype
                        }
                    }
            else:
                # For non-numpy original data, convert and compare
                try:
                    original_array = np.array(original)
                    if np.array_equal(loaded_data, original_array):
                        return {
                            'status': 'PASSED',
                            'summary': f'Data converted to numpy and exported correctly',
                            'details': {'loaded_shape': loaded_data.shape}
                        }
                    else:
                        return {
                            'status': 'FAILED',
                            'error': 'Converted numpy data content mismatch',
                            'details': None
                        }
                except Exception as e:
                    return {
                        'status': 'FAILED',
                        'error': f'Could not verify non-numpy data: {str(e)}',
                        'details': None
                    }
        else:
            # Multiple .npy files (list export)
            if not isinstance(original, list):
                return {
                    'status': 'FAILED',
                    'error': f'Expected list for multiple .npy files, got {type(original)}',
                    'details': None
                }
            
            if len(npy_files) != len(original):
                return {
                    'status': 'FAILED',
                    'error': f'Count mismatch: {len(npy_files)} files vs {len(original)} original items',
                    'details': None
                }
            
            # Sample verification
            npy_files.sort()
            sample_idx = 0
            loaded_item = np.load(npy_files[sample_idx])
            original_item = np.array(original[sample_idx]) if not isinstance(original[sample_idx], np.ndarray) else original[sample_idx]
            
            if np.array_equal(loaded_item, original_item):
                return {
                    'status': 'PASSED',
                    'summary': f'{len(npy_files)} numpy items exported correctly',
                    'details': {'file_count': len(npy_files)}
                }
            else:
                return {
                    'status': 'FAILED',
                    'error': 'List item content mismatch',
                    'details': None
                }
    
    def _verify_text_export(self, key: str, original: Any, txt_files: List[Path]) -> Dict[str, Any]:
        """Verify text file exports."""
        if len(txt_files) == 1 and txt_files[0].name == f"{key}.txt":
            # Single text file
            with open(txt_files[0], 'r') as f:
                loaded_content = f.read()
            
            if loaded_content == str(original):
                return {
                    'status': 'PASSED',
                    'summary': 'Text data exported correctly',
                    'details': {'content_length': len(loaded_content)}
                }
            else:
                return {
                    'status': 'FAILED',
                    'error': 'Text content mismatch',
                    'details': {
                        'original_length': len(str(original)),
                        'loaded_length': len(loaded_content)
                    }
                }
        else:
            return {
                'status': 'FAILED',
                'error': f'Unexpected text file structure: {[f.name for f in txt_files]}',
                'details': None
            }
    
    def _print_verification_summary(self):
        """Print overall verification summary."""
        total = len(self.verification_results)
        passed = sum(1 for result in self.verification_results.values() if result['status'] == 'PASSED')
        failed = sum(1 for result in self.verification_results.values() if result['status'] == 'FAILED')
        errors = sum(1 for result in self.verification_results.values() if result['status'] == 'ERROR')
        
        print(f"\n=== VERIFICATION SUMMARY ===")
        print(f"Total keys: {total}")
        print(f"✅ Passed: {passed}")
        print(f"❌ Failed: {failed}")
        print(f"⚠️  Errors: {errors}")
        print(f"Success rate: {passed/total*100:.1f}%" if total > 0 else "N/A")
    """Main processor class using Template Method pattern."""

class DataCollectionProcessor:
    """Main processor class using Template Method pattern."""
    
    def __init__(self, collection_dir: str, file_name: str, display: bool = False):
        self.collection_dir = Path(collection_dir)
        self.file_name = file_name
        self.collection_path = self.collection_dir / file_name
        self.output_base = self.collection_dir / f"{file_name.split('/')[-2]}/extracted_{file_name.split('.')[0].split('/')[-1]}"
        self.collection_set: Optional[Dict[str, Any]] = None
        self.display = display
        
        # Initialize exporters (Strategy Pattern)
        self.exporters = {
            'image': ImageExporter(),
            'numeric': NumericDataExporter(),
            'text': TextDataExporter()
        }
        
        self.displayer = ImageDisplayer()
    
    def process(self) -> None:
        """Template method defining the processing workflow."""
        self._validate_file()
        self._load_data()
        self._create_output_directory()
        self._print_data_info()
        self._display_images()
        self._cleanup()
    
    def _validate_file(self) -> None:
        if not self.collection_path.is_file():
            raise FileNotFoundError(f"File not found: {self.collection_path}")
        logger.info(f"Collection path: {self.collection_path}")
    
    def _load_data(self) -> None:
        self.collection_set = np.load(str(self.collection_path), allow_pickle=True)
    
    def _create_output_directory(self) -> None:
        """Create output directory structure."""
        self.output_base.mkdir(exist_ok=True)
    
    def _print_data_info(self) -> None:
        """Print information about loaded data."""
        if not self.collection_set:
            return
        
        for scale_key in ['rsD405_depth_scale', 'rsD435_depth_scale']:
            if scale_key in self.collection_set:
                val = self.collection_set[scale_key]
                summary = float(np.unique(val)[0]) if isinstance(val, np.ndarray) else val
                logger.info(f"{scale_key}: {summary}")
    
    def _display_images(self) -> None:
        """Display images using the ImageDisplayer."""
        if not self.collection_set:
            return
        
        # Get available image data (flexible - doesn't require all keys)
        rs1_images = self.collection_set.get('rsD405_color_images')
        rs2_images = self.collection_set.get('rsD435_color_images') 
        orbbec_images = self.collection_set.get('orbbec_color_images')
        digit_right_frames = self.collection_set.get('digit_right_frames')
        digit_left_frames = self.collection_set.get('digit_left_frames')
        grips = self.collection_set.get('gripper_widths')
        
        # Display whatever images are available
        if self.display:
            self.displayer.display_filtered_images(
                rs1_images=rs1_images,
                rs2_images=rs2_images,
                orbbec_images=orbbec_images,
                digit_right_frames=digit_right_frames,
                digit_left_frames=digit_left_frames,
                grips=grips
            )
    
    def _cleanup(self) -> None:
        """Clean up resources."""
        cv2.destroyAllWindows()
    
    def export_data(self) -> None:
        """Export all data to disk using appropriate strategies."""
        if not self.collection_set:
            logger.warning("No data loaded. Run process() first.")
            return

        for key, data in self.collection_set.items():
            logger.debug(f"Exporting key: {key}")
            key_dir = self.output_base / key
            key_dir.mkdir(exist_ok=True)
            
            exporter = self._get_exporter_for_data(data, key)
            exporter.export(data, key_dir, key)
    
    def _get_exporter_for_data(self, data: Any, key: str = "") -> DataExporter:
        """Determine appropriate exporter strategy based on data type and key name."""
        # First check if key name suggests data type
        image_keywords = ['image', 'depth', 'color', 'rgb', 'camera', 'frame']
        numeric_keywords = ['pose', 'position', 'joint', 'angle', 'gripper', 'width', 'scale', 'timestamp']
        
        key_lower = key.lower()
        
        # Key-based detection (more reliable)
        if any(keyword in key_lower for keyword in image_keywords):
            logger.debug(f"  -> Detected as IMAGE data based on key: {key}")
            return self.exporters['image']
        elif any(keyword in key_lower for keyword in numeric_keywords):
            logger.debug(f"  -> Detected as NUMERIC data based on key: {key}")
            return self.exporters['numeric']

        if isinstance(data, np.ndarray):
            logger.debug(f"  -> Shape-based detection for {key}: shape={data.shape}, ndim={data.ndim}")
            if (data.ndim == 4 or
                (data.ndim == 3 and data.shape[-1] in [1, 3, 4] and
                 all(dim > 10 for dim in data.shape[:2])) or
                data.ndim == 2):
                logger.debug(f"  -> Detected as IMAGE data based on shape")
                return self.exporters['image']
            else:
                logger.debug(f"  -> Detected as NUMERIC data based on shape")
                return self.exporters['numeric']
        elif isinstance(data, list) and data and isinstance(data[0], np.ndarray):
            first_item = data[0]
            logger.debug(f"  -> List detection for {key}: first_item.shape={first_item.shape}")
            if (first_item.ndim >= 2 and
                first_item.shape[-1] in [1, 3, 4] and
                all(dim > 10 for dim in first_item.shape[:2])):
                logger.debug(f"  -> Detected as IMAGE data (list)")
                return self.exporters['image']
            else:
                logger.debug(f"  -> Detected as NUMERIC data (list)")
                return self.exporters['numeric']
        else:
            logger.debug(f"  -> Detected as TEXT data")
            return self.exporters['text']
    
    def print_detailed_info(self) -> None:
        """Print detailed information about all keys in the dataset."""
        if not self.collection_set:
            print("No data loaded. Run process() first.")
            return
        
        for key, data in self.collection_set.items():
            shape_info = getattr(data, 'shape', 'N/A')
            print(f"Key: {key}, Type: {type(data)}, Shape: {shape_info}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = OmegaConf.load(Path(__file__).parent.parent / "config" / "data_extraction.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())
    collection_dir = cfg.collection_dir
    overwrite = OmegaConf.select(cfg, "overwrite", default=True)

    file_names = []
    for root, dirs, files in os.walk(collection_dir):
        for f in files:
            if f.endswith('.npz') and f != 'contact_depth_patches_index.npz':  # contact_depth_patches_index.npz lives in contact_depth_patches/ — not a recording NPZ
                extracted_folder_name = f"extracted_{f.split('.')[0]}"
                extracted_folder_path = os.path.join(root, extracted_folder_name)
                if overwrite or not os.path.isdir(extracted_folder_path):
                    full_path = os.path.join(f"{root.split('/')[-1]}", f)
                    file_names.append(full_path)

    file_names.sort()

    if not file_names:
        logger.warning(f"No .npz files to process in {collection_dir} (overwrite={overwrite}).")
        return

    logger.info(f"Found {len(file_names)} file(s) to process.")

    errors: list[tuple[str, Exception]] = []
    for file_name in file_names:
        logger.info(f"--- Processing: {file_name} ---")
        processor = DataCollectionProcessor(collection_dir, file_name, display=False)
        try:
            processor.process()
            processor.export_data()
            logger.info(f"Done: {file_name}")
        except Exception as e:
            logger.error(f"Failed: {file_name}: {e}")
            errors.append((file_name, e))

    logger.info("=" * 60)
    if errors:
        logger.error(f"Completed with {len(errors)}/{len(file_names)} failure(s):")
        for fname, err in errors:
            logger.error(f"  {fname}: {err}")
    else:
        logger.info(f"All {len(file_names)} file(s) extracted successfully.")


if __name__ == "__main__":
    main()