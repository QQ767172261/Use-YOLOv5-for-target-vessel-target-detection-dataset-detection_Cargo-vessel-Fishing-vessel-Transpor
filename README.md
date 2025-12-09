利用深度学习框架yolov5训练识别船舶目标检测数据集 识别6类![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3c802d7fc4f04e268dcc8888d42696cd.png)海洋6类船舶目标检测数据集
如何数据集已经包括6个类别
分别是：['general cargo ship', 'fishing boat', 'ore carrier', 'container ship', 'bulk cargo carrier', 'passenger ship']

general cargo ship' -> '普通货船'
'fishing boat' -> '捕鱼船'
'ore carrier' -> '矿石运输船'
'container ship' -> '集装箱船'
'bulk cargo carrier' -> '散货船'
'passenger ship' -> '客船'

总计图片7000张图像,分辨率是1920x1080像素
该数据集为原始数据集，未经图像预处理操作，
数据集是txt格式![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bd94ff83b5eb43a487c268397ea4121c.png)


构建一个用于海洋船舶目标检测的深度学习模型。、使用YOLOv5进行目标检测，并利用TensorFlow和PyTorch来实现这一目标。以下是详细的步骤：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/39612c53658a47b48acd6ea6e0f5fece.png)


1. **环境准备**：
   - 安装必要的库。
   - 下载并组织数据集。

2. **数据预处理**：
   - 确认数据集的划分和标签格式。
   - 格式化标签文件以便于YOLOv5使用（如果需要）。

3. **模型定义与训练**：
   - 使用YOLOv5进行目标检测。

4. **评估与可视化**：
   - 评估模型性能。
   - 可视化结果。

### 环境准备![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c39bfee54a044f808aa675c3c3343d2f.png)


首先，我们需要安装必要的库。您可以使用以下命令来设置环境：

```bash
pip install torch torchvision torchaudio pyyaml opencv-python-headless seaborn pandas matplotlib scikit-learn lxml
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

### 数据预处理

假设您的数据集已经下载并存储在`datasets/maritime_ships`目录中，其中包含`images`和`labels`子目录。`labels`子目录中的每个`.txt`文件对应一个图像文件，格式为YOLOv5所需的格式。

以下是确认数据集有效性和检查标签格式的脚本 `check_dataset.py`:

```python
[<title="Check Dataset Script for Maritime Ships">]
import os
from pathlib import Path

# Define paths
base_path = Path('datasets/maritime_ships')
train_images_dir = base_path / 'train/images'
train_labels_dir = base_path / 'train/labels'
val_images_dir = base_path / 'val/images'
val_labels_dir = base_path / 'val/labels'
test_images_dir = base_path / 'test/images'
test_labels_dir = base_path / 'test/labels'

# Function to check if label files exist for all images
def check_labels_exist(images_dir, labels_dir):
    missing_labels = []
    for img_file in images_dir.glob('*.jpg'):  # Adjust extension if necessary
        label_file = labels_dir / (img_file.stem + '.txt')
        if not label_file.exists():
            missing_labels.append(img_file.name)
    return missing_labels

# Check train set
missing_train_labels = check_labels_exist(train_images_dir, train_labels_dir)
if missing_train_labels:
    print(f"Missing train labels: {missing_train_labels}")
else:
    print("All train labels are present.")

# Check val set
missing_val_labels = check_labels_exist(val_images_dir, val_labels_dir)
if missing_val_labels:
    print(f"Missing val labels: {missing_val_labels}")
else:
    print("All val labels are present.")

# Check test set
missing_test_labels = check_labels_exist(test_images_dir, test_labels_dir)
if missing_test_labels:
    print(f"Missing test labels: {missing_test_labels}")
else:
    print("All test labels are present.")
```

### 模型定义与训练

我们将使用YOLOv5进行目标检测。以下是训练脚本 `train_detection.py`:

```python
[<title="Training Script for Maritime Ship Detection using YOLOv5">]
import subprocess

# Run YOLOv5 training command
command = [
    'python', 'train.py',
    '--img', '1080',          # Image size
    '--batch', '16',           # Batch size
    '--epochs', '50',          # Number of epochs
    '--data', '../datasets/maritime_ships/maritime_ships.yaml',  # Path to dataset YAML file
    '--cfg', './models/yolov5s.yaml',             # Model configuration
    '--weights', 'yolov5s.pt',                    # Pretrained weights
    '--project', '../runs/train',                 # Project directory
    '--name', 'maritime_ship_detection'           # Experiment name
]

subprocess.run(command)
```

### 创建YAML配置文件

确保您有一个正确的YAML配置文件 `maritime_ships.yaml` 来描述数据集。以下是示例配置文件：

```yaml
[<title="YOLOv5 Configuration File for Maritime Ships">]
train: ../datasets/maritime_ships/train/images
val: ../datasets/maritime_ships/val/images

nc: 6
names: ['general cargo ship', 'fishing boat', 'ore carrier', 'container ship', 'bulk cargo carrier', 'passenger ship']
```

将上述内容保存为 `datasets/maritime_ships/maritime_ships.yaml`。

### 评估与可视化

使用YOLOv5自带的评估脚本来评估目标检测模型。

```python
[<title="Evaluation Script for Maritime Ship Detection using YOLOv5">]
import subprocess

# Run YOLOv5 evaluation command
command = [
    'python', 'val.py',
    '--data', '../datasets/maritime_ships/maritime_ships.yaml',  # Path to dataset YAML file
    '--weights', '../runs/train/maritime_ship_detection/weights/best.pt',  # Path to best model weights
    '--img', '1080',                             # Image size
    '--conf', '0.5',                            # Confidence threshold
    '--iou-thres', '0.45',                      # IoU threshold
    '--task', 'val',                            # Task type
    '--save-json',                               # Save JSON results
    '--project', '../runs/val',                   # Project directory
    '--name', 'maritime_ship_detection_val'      # Experiment name
]

subprocess.run(command)
```

### 用户界面

我们将使用 PyQt5 创建一个简单的 GUI 来加载和运行模型进行实时预测。以下是用户界面脚本 `ui.py`:

```python
[<title="PyQt5 Main Window for Maritime Ship Detection">]
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import ultralytics.yolo.engine.model

# Load model
detection_model = ultralytics.yolo.engine.model.Model(cfg='./models/yolov5s.yaml').load('../runs/train/maritime_ship_detection/weights/best.pt')

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Maritime Ship Detection System")
        self.setGeometry(100, 100, 800, 600)

        self.initUI()

    def initUI(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout()

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.load_image_button = QPushButton("Load Image", self)
        self.load_image_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_image_button)

        self.start_prediction_button = QPushButton("Start Prediction", self)
        self.start_prediction_button.clicked.connect(self.start_prediction)
        self.layout.addWidget(self.start_prediction_button)

        self.stop_prediction_button = QPushButton("Stop Prediction", self)
        self.stop_prediction_button.clicked.connect(self.stop_prediction)
        self.layout.addWidget(self.stop_prediction_button)

        self.central_widget.setLayout(self.layout)

        self.image_path = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "", "Images (*.png *.jpg *.jpeg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            self.display_image(file_name)

    def display_image(self, path):
        pixmap = QPixmap(path)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

    def start_prediction(self):
        if self.image_path is not None and not self.timer.isActive():
            self.timer.start(30)  # Update frame every 30 ms

    def stop_prediction(self):
        if self.timer.isActive():
            self.timer.stop()
            self.image_label.clear()

    def update_frame(self):
        original_image = cv2.imread(self.image_path)
        image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

        # Detection
        detection_results = detection_model(image_rgb, size=1080)[0].boxes.data.cpu().numpy()
        for result in detection_results:
            x1, y1, x2, y2, conf, cls = result
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls = int(cls)

            # Map class ID to name
            class_names = ['general cargo ship', 'fishing boat', 'ore carrier', 'container ship', 'bulk cargo carrier', 'passenger ship']
            class_name = class_names[cls]

            # Draw bounding box
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Put text
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(image_rgb, f'{class_name} ({conf:.2f})', (x1, y1 - 10), font, 0.9, (0, 255, 0), 2)

        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

请确保将路径替换为您实际的路径。

### 使用说明

1. **配置路径**：
   - 确保 `datasets/maritime_ships` 目录结构正确，并且包含 `train`、`val` 和 `test` 子目录。
   - 确保 `runs/train/maritime_ship_detection/weights/best.pt` 是训练好的 YOLOv5 模型权重路径。

2. **运行脚本**：
   - 在终端中运行 `check_dataset.py` 脚本来检查数据集的有效性。
   - 在终端中运行 `train_detection.py` 脚本来训练目标检测模型。
   - 在终端中运行 `evaluate_detection.py` 来评估目标检测模型性能。
   - 在终端中运行 `ui.py` 来启动 GUI 应用程序。

3. **注意事项**：
   - 确保所有必要的工具箱已安装，特别是 TensorFlow 和 PyQt5。
   - 根据需要调整参数，如 `epochs` 和 `batch_size`。

### 示例

假设您的数据文件夹结构如下：
```
datasets/
└── maritime_ships/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

并且每个数据集中包含相应的图像和标签文件。运行 `ui.py` 后，您可以点击按钮来加载图像并进行海洋船舶目标检测。

### 总结

通过上述步骤，我们可以构建一个全面的基于深度学习的海洋船舶目标检测系统，包括数据集准备、环境部署、数据预处理、模型定义、训练、评估、结果分析、可视化以及用户界面开发。以下是所有相关的代码文件：

1. **数据检查** (`check_dataset.py`)
2. **目标检测训练脚本** (`train_detection.py`)
3. **YOLOv5 配置文件** (`maritime_ships.yaml`)
4. **目标检测评估脚本** (`evaluate_detection.py`)
5. **用户界面** (`ui.py`)

希望这些信息对你有所帮助！如果您有任何问题或需要进一步的帮助，请告诉我。
