# Individual Project Reflection



**Name:** Sahitya Vatsavayi  

**Date:** 28 November 2026  

**Project:** AIML-04 Autonomous Driving Perception Stack



## 1. What I owned



I worked on developing and validating a modular autonomous-driving perception prototype. My work involved:



- Setting up the project structure, Python environment and dependencies.

- Running the object detection and tracking pipeline using synthetic driving data.

- Exploring object detection outputs and tracking results.

- Implementing and testing classical lane detection using OpenCV.

- Working with the monocular depth estimation component.

- Exploring obstacle-response simulation and closed-loop braking scenarios.

- Working with ONNX model export and CPU inference benchmarking.

- Running tests, debugging issues and documenting the results and limitations.



## 2. What I learned



Through this project, I gained practical experience with computer vision, object tracking, lane detection, monocular depth estimation and autonomous-driving simulation concepts.



I learned how detection and tracking outputs can be used to support obstacle monitoring and how a closed-loop simulation can demonstrate braking behaviour.



I also learned about ONNX model deployment and the importance of measuring inference latency rather than assuming that model optimization always produces significant improvements.



The project improved my understanding of testing, debugging, environment setup and documenting technical limitations.



## 3. What I measured myself



The following results were obtained from the local prototype and synthetic test data:



- The synthetic dataset analysis covered 400 images and 5,725 objects.

- Classical lane detection was tested on 40 synthetic samples.

- Ego-lane detection succeeded in 100% of those samples.

- Mean classical lane-detection processing time was approximately 2.824 ms.

- The tolerant lane IoU score was approximately 0.5209.

- The stopped-vehicle closed-loop scenario completed without collision, with a minimum gap of 11.10 m.

- The pedestrian scenario also completed without collision, with a minimum gap of approximately 13.70 m.

- ONNX Runtime CPU benchmarking showed approximately 1.03x the PyTorch CPU throughput in the recorded benchmark.



These results demonstrate prototype behaviour on the available test data. They do not establish real-world autonomous-driving performance.



## 4. What did not work and why



Some assignment requirements could not be fully validated in my local environment.



- Real BDD100K or KITTI dataset analysis and YOLO fine-tuning were not verified.

- The comparison between classical lane detection and a trained segmentation model remained incomplete.

- MiDaS depth estimates were not validated against real-world ground-truth distances.

- Full CARLA and ROS 2 integration was not verified end to end.

- TensorRT optimization could not be tested because my laptop has AMD integrated graphics and does not provide an NVIDIA CUDA environment.

- W\&B experiment logging was not fully verified.



These limitations were mainly related to hardware availability, environment constraints and the time available for the project.



## 5. What I would do differently / next



If I continued this project, I would:



- Validate the detection pipeline using a real BDD100K or KITTI dataset.

- Fine-tune and evaluate YOLO using real annotated data.

- Complete a quantitative comparison between classical lane detection and segmentation-based lane detection.

- Validate monocular depth estimates against ground-truth distances.

- Complete and test the CARLA–ROS 2 integration.

- Benchmark TensorRT on a compatible NVIDIA GPU.

- Complete W\&B experiment tracking and improve reproducibility.

- Test the system under a wider range of road, lighting and traffic conditions.



## 6. Honesty statement



AI assistance was used during project development for guidance, code generation and debugging. I reviewed and ran the available components and local tests on my laptop.



I verified the synthetic-data analysis, classical lane-detection experiments, obstacle-response simulation scenarios and ONNX CPU benchmark results documented in this reflection.



Real-world dataset fine-tuning, segmentation-model comparison, full CARLA–ROS 2 integration, TensorRT GPU optimization and complete W\&B logging remain unverified. The project should therefore be considered a prototype rather than a production-ready autonomous-driving system.
