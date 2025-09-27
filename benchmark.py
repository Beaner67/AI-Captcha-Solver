"""
Performance Benchmarking Script for AI CAPTCHA Solver
Comprehensive performance testing and optimization analysis.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import argparse
from datetime import datetime
import psutil
import GPUtil
from logging_config import setup_logging, PerformanceLogger

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.captcha_inference import CaptchaInference
from model.captcha_cnn_model import CaptchaCNNModel
from dataset.preprocess_captcha_data import CaptchaPreprocessor
from config import get_config


class PerformanceBenchmark:
    """
    Comprehensive performance benchmarking for the CAPTCHA solver system.
    """
    
    def __init__(self, config=None):
        """
        Initialize the benchmark system.
        
        Args:
            config: Configuration object
        """
        self.config = config or get_config()
        self.logger = setup_logging(level="INFO", log_file="benchmark")
        self.results = {}
        
        # System information
        self.system_info = self._get_system_info()
        
    def _get_system_info(self) -> Dict[str, str]:
        """Get system hardware information."""
        info = {
            "CPU": f"{psutil.cpu_count()} cores @ {psutil.cpu_freq().max:.0f} MHz",
            "RAM": f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
            "Python": sys.version.split()[0],
        }
        
        # GPU information
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu_info = []
                for gpu in gpus:
                    gpu_info.append(f"{gpu.name} ({gpu.memoryTotal} MB)")
                info["GPU"] = ", ".join(gpu_info)
            else:
                info["GPU"] = "None detected"
        except:
            info["GPU"] = "Detection failed"
        
        return info
    
    def benchmark_data_loading(self, num_samples: int = 1000) -> Dict[str, float]:
        """
        Benchmark data loading and preprocessing performance.
        
        Args:
            num_samples: Number of samples to test
            
        Returns:
            Performance metrics
        """
        self.logger.info(f"🔄 Benchmarking data loading with {num_samples} samples...")
        
        with PerformanceLogger("Data Loading Benchmark", self.logger):
            # Test image loading
            start_time = time.time()
            
            preprocessor = CaptchaPreprocessor(
                images_dir=self.config.data.images_dir,
                labels_file=self.config.data.labels_file,
                image_width=self.config.model.image_width,
                image_height=self.config.model.image_height
            )
            
            # Load sample images
            image_paths, labels = preprocessor.load_dataset()
            sample_paths = image_paths[:min(num_samples, len(image_paths))]
            
            # Preprocess images
            processed_images = []
            for path in sample_paths:
                try:
                    img = preprocessor.load_image(path)
                    processed_images.append(img)
                except Exception as e:
                    self.logger.warning(f"Failed to load {path}: {e}")
            
            end_time = time.time()
            
            # Calculate metrics
            total_time = end_time - start_time
            avg_time_per_image = total_time / len(processed_images) if processed_images else 0
            images_per_second = len(processed_images) / total_time if total_time > 0 else 0
            
            metrics = {
                "total_time": total_time,
                "images_processed": len(processed_images),
                "avg_time_per_image": avg_time_per_image,
                "images_per_second": images_per_second,
                "success_rate": len(processed_images) / len(sample_paths) if sample_paths else 0
            }
            
            self.logger.info(f"📊 Data Loading Results:")
            self.logger.info(f"  Total time: {total_time:.2f}s")
            self.logger.info(f"  Images processed: {len(processed_images)}")
            self.logger.info(f"  Avg time per image: {avg_time_per_image*1000:.1f}ms")
            self.logger.info(f"  Images per second: {images_per_second:.1f}")
            self.logger.info(f"  Success rate: {metrics['success_rate']:.1%}")
            
            return metrics
    
    def benchmark_model_inference(self, num_samples: int = 100) -> Dict[str, float]:
        """
        Benchmark model inference performance.
        
        Args:
            num_samples: Number of samples to test
            
        Returns:
            Performance metrics
        """
        self.logger.info(f"🧠 Benchmarking model inference with {num_samples} samples...")
        
        # Check if model exists
        model_paths = [self.config.inference.best_model_path, self.config.inference.final_model_path]
        model_path = None
        
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if not model_path:
            self.logger.error("❌ No trained model found for inference benchmark")
            return {}
        
        with PerformanceLogger("Model Inference Benchmark", self.logger):
            try:
                # Initialize inference system
                inference = CaptchaInference(
                    model_path=model_path,
                    image_height=self.config.model.image_height,
                    image_width=self.config.model.image_width,
                    captcha_length=self.config.model.captcha_length
                )
                
                # Get test images
                preprocessor = CaptchaPreprocessor(
                    images_dir=self.config.data.images_dir,
                    labels_file=self.config.data.labels_file
                )
                
                image_paths, labels = preprocessor.load_dataset()
                test_paths = image_paths[:min(num_samples, len(image_paths))]
                
                if not test_paths:
                    self.logger.error("❌ No test images available")
                    return {}
                
                # Single image inference benchmark
                single_times = []
                for i, path in enumerate(test_paths[:10]):  # Test first 10 for single inference
                    try:
                        start_time = time.time()
                        inference.predict_single_image(path)
                        end_time = time.time()
                        single_times.append(end_time - start_time)
                    except Exception as e:
                        self.logger.warning(f"Single inference failed for {path}: {e}")
                
                # Batch inference benchmark
                batch_sizes = [1, 8, 16, 32]
                batch_results = {}
                
                for batch_size in batch_sizes:
                    if batch_size > len(test_paths):
                        continue
                    
                    batch_paths = test_paths[:batch_size]
                    start_time = time.time()
                    
                    try:
                        results = inference.predict_batch(batch_paths, batch_size=batch_size)
                        end_time = time.time()
                        
                        total_time = end_time - start_time
                        avg_time_per_image = total_time / len(results)
                        images_per_second = len(results) / total_time
                        
                        batch_results[batch_size] = {
                            "total_time": total_time,
                            "avg_time_per_image": avg_time_per_image,
                            "images_per_second": images_per_second,
                            "batch_size": batch_size
                        }
                        
                    except Exception as e:
                        self.logger.warning(f"Batch inference failed for batch size {batch_size}: {e}")
                
                # Calculate metrics
                metrics = {
                    "single_inference": {
                        "avg_time": np.mean(single_times) if single_times else 0,
                        "std_time": np.std(single_times) if single_times else 0,
                        "min_time": np.min(single_times) if single_times else 0,
                        "max_time": np.max(single_times) if single_times else 0
                    },
                    "batch_inference": batch_results,
                    "model_path": model_path,
                    "model_parameters": inference.model.count_params() if hasattr(inference, 'model') else 0
                }
                
                self.logger.info(f"📊 Inference Results:")
                self.logger.info(f"  Single inference avg: {metrics['single_inference']['avg_time']*1000:.1f}ms")
                self.logger.info(f"  Model parameters: {metrics['model_parameters']:,}")
                
                for batch_size, result in batch_results.items():
                    self.logger.info(f"  Batch {batch_size}: {result['images_per_second']:.1f} img/s")
                
                return metrics
                
            except Exception as e:
                self.logger.error(f"❌ Inference benchmark failed: {e}")
                return {}
    
    def benchmark_memory_usage(self) -> Dict[str, float]:
        """
        Benchmark memory usage during different operations.
        
        Returns:
            Memory usage metrics
        """
        self.logger.info("💾 Benchmarking memory usage...")
        
        import tracemalloc
        
        metrics = {}
        
        # Memory usage during data loading
        tracemalloc.start()
        data_metrics = self.benchmark_data_loading(100)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        metrics["data_loading"] = {
            "peak_memory_mb": peak / (1024 * 1024),
            "current_memory_mb": current / (1024 * 1024)
        }
        
        # Memory usage during inference
        tracemalloc.start()
        inference_metrics = self.benchmark_model_inference(50)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        metrics["inference"] = {
            "peak_memory_mb": peak / (1024 * 1024),
            "current_memory_mb": current / (1024 * 1024)
        }
        
        self.logger.info(f"📊 Memory Usage:")
        self.logger.info(f"  Data loading peak: {metrics['data_loading']['peak_memory_mb']:.1f} MB")
        self.logger.info(f"  Inference peak: {metrics['inference']['peak_memory_mb']:.1f} MB")
        
        return metrics
    
    def benchmark_end_to_end(self, num_samples: int = 50) -> Dict[str, float]:
        """
        Benchmark complete end-to-end pipeline performance.
        
        Args:
            num_samples: Number of samples to test
            
        Returns:
            End-to-end performance metrics
        """
        self.logger.info(f"🚀 Benchmarking end-to-end pipeline with {num_samples} samples...")
        
        with PerformanceLogger("End-to-End Benchmark", self.logger):
            start_time = time.time()
            
            # Data loading
            data_start = time.time()
            preprocessor = CaptchaPreprocessor(
                images_dir=self.config.data.images_dir,
                labels_file=self.config.data.labels_file
            )
            image_paths, labels = preprocessor.load_dataset()
            test_paths = image_paths[:min(num_samples, len(image_paths))]
            data_time = time.time() - data_start
            
            # Model inference
            inference_start = time.time()
            model_path = None
            for path in [self.config.inference.best_model_path, self.config.inference.final_model_path]:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path:
                inference = CaptchaInference(model_path=model_path)
                results = inference.predict_batch(test_paths)
                inference_time = time.time() - inference_start
            else:
                self.logger.error("❌ No model found for end-to-end benchmark")
                return {}
            
            total_time = time.time() - start_time
            
            # Calculate accuracy if ground truth available
            accuracy = 0
            if labels:
                correct = 0
                for i, (filename, predicted_text, _, _) in enumerate(results):
                    if i < len(test_paths):
                        true_label = labels[image_paths.index(test_paths[i])]
                        if predicted_text == true_label:
                            correct += 1
                accuracy = correct / len(results) if results else 0
            
            metrics = {
                "total_time": total_time,
                "data_loading_time": data_time,
                "inference_time": inference_time,
                "samples_processed": len(results),
                "avg_time_per_sample": total_time / len(results) if results else 0,
                "samples_per_second": len(results) / total_time if total_time > 0 else 0,
                "accuracy": accuracy,
                "data_loading_percentage": (data_time / total_time) * 100,
                "inference_percentage": (inference_time / total_time) * 100
            }
            
            self.logger.info(f"📊 End-to-End Results:")
            self.logger.info(f"  Total time: {total_time:.2f}s")
            self.logger.info(f"  Samples processed: {len(results)}")
            self.logger.info(f"  Avg time per sample: {metrics['avg_time_per_sample']*1000:.1f}ms")
            self.logger.info(f"  Samples per second: {metrics['samples_per_second']:.1f}")
            self.logger.info(f"  Accuracy: {accuracy:.1%}")
            self.logger.info(f"  Data loading: {metrics['data_loading_percentage']:.1f}%")
            self.logger.info(f"  Inference: {metrics['inference_percentage']:.1f}%")
            
            return metrics
    
    def generate_report(self, output_file: str = "benchmark_report.html") -> None:
        """
        Generate a comprehensive HTML benchmark report.
        
        Args:
            output_file: Output HTML file path
        """
        self.logger.info(f"📄 Generating benchmark report: {output_file}")
        
        # Collect all results
        all_results = {
            "system_info": self.system_info,
            "data_loading": self.results.get("data_loading", {}),
            "model_inference": self.results.get("model_inference", {}),
            "memory_usage": self.results.get("memory_usage", {}),
            "end_to_end": self.results.get("end_to_end", {})
        }
        
        # Generate HTML report
        html_content = self._generate_html_report(all_results)
        
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        self.logger.info(f"✅ Benchmark report saved to: {output_file}")
    
    def _generate_html_report(self, results: Dict) -> str:
        """Generate HTML content for the benchmark report."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>AI CAPTCHA Solver - Performance Benchmark Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .metric {{ display: inline-block; margin: 10px; padding: 10px; background: #f9f9f9; border-radius: 3px; }}
                .metric-value {{ font-size: 24px; font-weight: bold; color: #333; }}
                .metric-label {{ font-size: 12px; color: #666; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🤖 AI CAPTCHA Solver - Performance Benchmark Report</h1>
                <p>Generated on: {timestamp}</p>
            </div>
            
            <div class="section">
                <h2>🖥️ System Information</h2>
                <table>
        """
        
        for key, value in results["system_info"].items():
            html += f"<tr><td><strong>{key}</strong></td><td>{value}</td></tr>"
        
        html += """
                </table>
            </div>
        """
        
        # Add performance metrics sections
        for section_name, section_data in results.items():
            if section_name == "system_info" or not section_data:
                continue
                
            html += f"""
            <div class="section">
                <h2>📊 {section_name.replace('_', ' ').title()}</h2>
            """
            
            if isinstance(section_data, dict):
                for key, value in section_data.items():
                    if isinstance(value, dict):
                        html += f"<h3>{key.replace('_', ' ').title()}</h3><table>"
                        for sub_key, sub_value in value.items():
                            html += f"<tr><td>{sub_key}</td><td>{sub_value}</td></tr>"
                        html += "</table>"
                    else:
                        html += f"<div class='metric'><div class='metric-value'>{value}</div><div class='metric-label'>{key}</div></div>"
            
            html += "</div>"
        
        html += """
            <div class="section">
                <h2>📈 Recommendations</h2>
                <ul>
                    <li>For production deployment, use batch inference with optimal batch size</li>
                    <li>Consider model quantization for reduced memory usage</li>
                    <li>Monitor memory usage during high-volume processing</li>
                    <li>Use GPU acceleration for faster inference</li>
                </ul>
            </div>
        </body>
        </html>
        """
        
        return html
    
    def run_full_benchmark(self) -> Dict[str, Dict]:
        """
        Run complete benchmark suite.
        
        Returns:
            Complete benchmark results
        """
        self.logger.info("🚀 Starting full benchmark suite...")
        
        # Run all benchmarks
        self.results["data_loading"] = self.benchmark_data_loading(1000)
        self.results["model_inference"] = self.benchmark_model_inference(100)
        self.results["memory_usage"] = self.benchmark_memory_usage()
        self.results["end_to_end"] = self.benchmark_end_to_end(50)
        
        # Generate report
        self.generate_report()
        
        self.logger.info("✅ Full benchmark suite completed!")
        
        return self.results


def main():
    """Main function for running benchmarks."""
    parser = argparse.ArgumentParser(description='AI CAPTCHA Solver Performance Benchmark')
    parser.add_argument('--samples', type=int, default=100,
                       help='Number of samples for testing')
    parser.add_argument('--output', type=str, default='benchmark_report.html',
                       help='Output HTML report file')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick benchmark (fewer samples)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = get_config()
    
    # Create benchmark instance
    benchmark = PerformanceBenchmark(config)
    
    if args.quick:
        # Quick benchmark
        benchmark.benchmark_data_loading(100)
        benchmark.benchmark_model_inference(20)
        benchmark.generate_report(args.output)
    else:
        # Full benchmark
        benchmark.run_full_benchmark()
    
    print(f"📊 Benchmark completed! Check {args.output} for detailed results.")


if __name__ == "__main__":
    main()
