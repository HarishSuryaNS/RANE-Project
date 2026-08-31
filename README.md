# 🦾 RANE Cobot Project

## Synchronization and Vision-Guided Control of Two Dobot Nova 5 Collaborative Robots

This repository contains selected work developed during my **3-month internship at Rane Madras Limited** from **01/06/2026 to 31/08/2026**.

The project focuses on the synchronization and vision-guided operation of **two Dobot Nova 5 collaborative robots (Cobots)**, integrating robot control, coordinate-based motion, computer vision, depth sensing, and ROS 2 technologies.

---

## 📌 Project Overview

The objective of this project was to develop a robotic system capable of coordinating two Dobot Nova 5 collaborative robots and using vision-based information to support robotic automation.

The work involved robot motion control, coordinate generation, synchronized operation of two cobots, vision-based control, and development of pick-and-place applications.

The system combines **robotics, computer vision, depth sensing, and ROS 2** to enable accurate and coordinated robotic operation.

---

## 🎯 Objectives

* Synchronization of two Dobot Nova 5 collaborative robots
* Point and coordinate-based robot control
* XYZ coordinate generation and handling
* Coordinated robotic motion
* Vision-based object detection and localization
* 2D-to-3D coordinate conversion
* Depth-based object positioning
* Vision-guided pick-and-place
* Integration of computer vision with robotic control

---

## 🦾 Hardware

* **2 × Dobot Nova 5 Collaborative Robots**
* **Intel RealSense D457 Depth Camera**
* Robotic gripper / end-effector
* Workstation for robot and vision control

---

## 💻 Software & Technologies

* Ubuntu 24.04 LTS
* ROS 2 Jazzy Jalisco
* Python 3.12
* MoveIt 2
* Gazebo
* OpenCV
* Intel RealSense SDK
* NumPy
* Open3D
* Ultralytics YOLO
* RViz

---

## 📂 Repository Contents

This repository contains selected files developed during the internship:

```text
RANE-Cobot-Project/
│
├── Points_and_Coordinates.py
├── XYZ_Points_and_Coordinates.py
├── Vision_Control.py
└── Harish Surya N S - RANE Internship Report.docx
```

### `Points_and_Coordinates.py`

Python implementation for point-based robotic operation and coordinated movement of the Dobot Nova 5 cobots.

### `XYZ_Points_and_Coordinates.py`

Implementation focused on XYZ coordinate-based robotic control and point handling.

### `Vision_Control.py`

Python implementation integrating vision-based information with robotic control for vision-guided operation.

### `Harish Surya N S - RANE Internship Report.docx`

Complete internship report documenting the project, methodology, implementation, experiments, results, and development carried out during the internship.

---

## 🚀 Key Features & Work Completed

* RGB image acquisition
* Depth image acquisition
* Computer vision integration
* Object detection and localization
* Coordinate extraction
* XYZ point calculation
* Point-based robot control
* Two-cobot communication
* Synchronized robotic motion
* Coordinated pick-and-place operation
* Vision-guided robotic control
* ROS 2 integration
* MoveIt 2-based robotic motion planning
* Depth-based spatial information
* Point cloud generation and 3D perception experiments

---

## 🤖 Dual Cobot Synchronization

A major part of the internship involved the **synchronization of two Dobot Nova 5 collaborative robots**.

The system was developed to coordinate the motion of both robots and execute synchronized operations. This included communication, point-based motion, coordinated trajectories, and synchronized pick-and-place operations.

The implementation explored synchronized joint-space motion and coordinated robotic movement for multi-cobot applications.

---

## 👁️ Vision & 3D Perception

The project also explored the integration of an **Intel RealSense depth camera** with the robotic system.

The vision pipeline involved:

```text
RGB + Depth
     ↓
Object Detection
     ↓
Object Localization
     ↓
Depth Measurement
     ↓
3D / XYZ Coordinate Calculation
     ↓
Robot Coordinate Estimation
     ↓
Cobot Motion
     ↓
Pick-and-Place
```

The work included experiments with depth data, point clouds, object localization, and vision-guided robotic control.

---

## 📅 Internship Progress

### June 2026 — Robot Control & Synchronization

* Individual Dobot Nova 5 robot operation
* Point-to-point motion
* Trajectory planning
* Robot programming
* ROS 2 environment setup
* Installation and commissioning of two cobots
* Communication between two robots
* Software-level synchronization
* Initial synchronized pick-and-place operation

### July 2026 — Vision Integration

* Depth camera integration
* RGB and depth acquisition
* Computer vision experiments
* Object detection
* Object localization
* YOLO-based detection experiments
* Camera mounting and setup
* Coordinate and calibration studies
* Point cloud and 3D perception experiments

### August 2026 — Integrated Robotic System

* Development of coordinate-based control
* XYZ point handling
* Vision-based robotic control
* Dual-cobot synchronized operation
* Pick-and-place implementation
* 3D perception experiments
* Integration and testing of the developed system

---

## 👤 Author & Contribution

### Developed by

**Harish Surya N S**

B.E. Mechatronics Engineering
Chennai Institute of Technology

**Internship:** Rane Madras Limited
**Duration:** 01/06/2026 – 31/08/2026
**Project:** Synchronization and Vision-Guided Control of Two Dobot Nova 5 Collaborative Robots

The Python implementations and internship report included in this repository were developed by **Harish Surya N S** as part of the internship project.

---

## 👥 Contributors

* **Harish Surya N S**
* **Dhanush Raj**

---

## 📜 Attribution & Disclaimer

This repository contains selected work from an engineering internship project.

The original implementations and documentation authored by **Harish Surya N S** are identified within the respective files.

Third-party software, libraries, frameworks, robot drivers, SDKs, and tools remain the property of their respective authors and organizations.

This repository does not claim ownership of third-party technologies or proprietary materials belonging to Rane Madras Limited or other organizations.

---

## 🚧 Project Status

**Internship project completed — August 2026**

The repository contains selected implementations and documentation developed during the internship. The work represents the development, testing, and experimentation carried out as part of the project.

---

## ⭐ Technologies

**Robotics:**
Dobot Nova 5 • ROS 2 • MoveIt 2 • Gazebo

**Computer Vision:**
OpenCV • YOLO • Intel RealSense • Open3D

**Programming:**
Python • NumPy

**Application:**
Dual-Cobot Synchronization • 3D Perception • Vision-Guided Robotics • Pick-and-Place
