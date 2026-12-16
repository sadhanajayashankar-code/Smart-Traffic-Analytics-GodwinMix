# Smart Traffic Analytics with GodwinMix MCP Integration

## Project Overview

Smart Traffic Analytics is an AI-powered traffic monitoring system developed using Python, OpenCV, and YOLOv8.

The system detects, tracks, and classifies vehicles from traffic videos and generates useful traffic statistics.

The project also explores integration with GodwinMix through Model Context Protocol (MCP) to enable AI-powered control of live video production and broadcasting workflows.

## Project Objectives

- Detect vehicles in traffic videos using YOLOv8.
- Track vehicles across video frames using ByteTrack.
- Identify different vehicle categories.
- Count vehicles crossing a predefined counting line.
- Generate traffic statistics and reports.
- Export traffic data into CSV files.
- Visualize traffic analytics using Streamlit.
- Explore AI-based GodwinMix control through MCP integration.

## Technologies Used

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- ByteTrack
- Pandas
- Streamlit
- Model Context Protocol (MCP)
- GodwinMix

## Key Features

### 1. Vehicle Detection

Uses YOLOv8 to detect objects in traffic videos.

### 2. Vehicle Tracking

Uses ByteTrack to track detected objects across video frames.

### 3. Vehicle Classification

Identifies the following categories:

- Cars
- Motorcycles
- Buses
- Trucks
- People

### 4. Traffic Counting

Counts vehicles crossing a predefined counting line.

### 5. Traffic Data Export

Stores traffic statistics in CSV format for further analysis.

### 6. Traffic Analytics Dashboard

Uses Streamlit to display traffic statistics and analytics.

### 7. GodwinMix MCP Integration (In Progress)

Explores connecting an AI agent to GodwinMix using MCP tools.

Planned capabilities:

- Read current mixer state.
- List available video sources.
- Switch between scenes.
- Control scene items and sources.
- Take snapshots.
- Save and revert configurations.
- Display traffic analytics in live broadcasting workflows.

## Project Structure

```text
Moving_Object_Detection/
|
|-- input_videos/
|   |-- traffic_video.mp4
|
|-- output_videos/
|   |-- traffic_analytics.mp4
|   |-- traffic_counts.csv
|
|-- src/
|   |-- test_video.py
|   |-- motion_detection.py
|   |-- traffic_analytics.py
|   |-- dashboard_traffic_analytics.py
|
|-- README.md
|-- requirements.txt
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Moving_Object_Detection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
python -m pip install ultralytics opencv-python pandas streamlit
```

## How to Run the Project

### Run Traffic Analytics

```bash
python src/traffic_analytics.py
```

### Run Streamlit Dashboard

```bash
python -m streamlit run src/dashboard_traffic_analytics.py
```

Open the local URL displayed in the terminal to access the dashboard.

## GodwinMix MCP Integration

A separate GodwinMix MCP project has been configured to explore AI-based control of the GodwinMix application.

MCP tool discovery has been tested successfully.

However, the local GodwinMix API connection at `127.0.0.1:8080` is not yet responding.

Completing the API connection and testing actual mixer control are still pending.

## Future Enhancements

- Improve vehicle detection and tracking accuracy.
- Implement real-time traffic monitoring.
- Display live vehicle counts.
- Integrate traffic analytics with GodwinMix.
- Create live traffic news graphics.
- Generate information banners.
- Enable AI-based scene switching through MCP.
- Develop an AI-powered traffic broadcasting workflow.

## Project Status

**Current Stage: Prototype Development**

The traffic detection and analytics workflow has been developed.

GodwinMix MCP connectivity and complete live broadcasting integration are currently in progress.

## Author

Developed as a Smart Traffic Analytics and AI-powered broadcasting integration project.

## Acknowledgements

- Ultralytics YOLO
- OpenCV
- Streamlit
- ByteTrack
- Model Context Protocol (MCP)
- GodwinMix
