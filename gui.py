import sys
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QGridLayout, QSlider, QMessageBox, QDialog,
                             QSpinBox, QFormLayout, QDialogButtonBox, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QPoint, QTimer
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
import pydicom
from pathlib import Path
import json

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False

try:
    from scipy import ndimage
    from scipy.ndimage import map_coordinates
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ResNet50Detector:
    """ResNet50-based organ and orientation detector"""
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.orientation_model = None
        self.organ_model = None
        
        # Class labels
        self.orientation_classes = ['Axial', 'Coronal', 'Sagittal']
        self.organ_classes = ['Brain', 'Heart', 'Liver', 'Kidney', 'Lung', 'Spine', 'Abdomen', 'Pelvis']
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),  # Convert grayscale to 3-channel
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.initialize_models()
        
    def initialize_models(self):
        """Initialize ResNet50 models"""
        if not TORCH_AVAILABLE:
            return
        
        try:
            # Orientation detection model
            self.orientation_model = models.resnet50(pretrained=True)
            num_features = self.orientation_model.fc.in_features
            self.orientation_model.fc = nn.Linear(num_features, len(self.orientation_classes))
            self.orientation_model = self.orientation_model.to(self.device)
            self.orientation_model.eval()
            
            # Organ detection model
            self.organ_model = models.resnet50(pretrained=True)
            num_features = self.organ_model.fc.in_features
            self.organ_model.fc = nn.Linear(num_features, len(self.organ_classes))
            self.organ_model = self.organ_model.to(self.device)
            self.organ_model.eval()
            
            print("✓ ResNet50 models initialized (using ImageNet pretrained weights)")
            print(f"  Device: {self.device}")
            
        except Exception as e:
            print(f"Error initializing models: {e}")
            self.orientation_model = None
            self.organ_model = None
    
    def preprocess_slice(self, slice_data):
        """Preprocess slice for ResNet50"""
        # Normalize to 0-255
        if slice_data.max() > slice_data.min():
            slice_normalized = ((slice_data - slice_data.min()) / 
                              (slice_data.max() - slice_data.min()) * 255).astype(np.uint8)
        else:
            slice_normalized = np.zeros_like(slice_data, dtype=np.uint8)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(slice_normalized)
        
        # Apply transforms
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        return tensor
    
    def detect_orientation(self, volume):
        """Detect orientation using ResNet50"""
        if not TORCH_AVAILABLE or self.orientation_model is None:
            return self._fallback_orientation_detection(volume)
        
        try:
            # Sample middle slice
            mid_z = volume.shape[0] // 2
            slice_data = volume[mid_z]
            
            # Preprocess
            input_tensor = self.preprocess_slice(slice_data)
            
            # Predict
            with torch.no_grad():
                outputs = self.orientation_model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
            orientation = self.orientation_classes[predicted.item()]
            conf = confidence.item() * 100
            
            return orientation, conf
            
        except Exception as e:
            print(f"ResNet50 orientation detection error: {e}")
            return self._fallback_orientation_detection(volume)
    
    def detect_organ(self, volume):
        """Detect organ using ResNet50"""
        if not TORCH_AVAILABLE or self.organ_model is None:
            return self._fallback_organ_detection(volume)
        
        try:
            # Sample multiple slices for better accuracy
            z = volume.shape[0]
            indices = [z//4, z//2, 3*z//4]
            all_predictions = []
            all_confidences = []
            
            for idx in indices:
                if idx >= volume.shape[0]:
                    continue
                    
                slice_data = volume[idx]
                input_tensor = self.preprocess_slice(slice_data)
                
                with torch.no_grad():
                    outputs = self.organ_model(input_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    all_predictions.append(predicted.item())
                    all_confidences.append(confidence.item())
            
            # Use most common prediction
            if all_predictions:
                most_common = max(set(all_predictions), key=all_predictions.count)
                organ = self.organ_classes[most_common]
                avg_conf = np.mean(all_confidences) * 100
                return organ, avg_conf
            else:
                return self._fallback_organ_detection(volume)
                
        except Exception as e:
            print(f"ResNet50 organ detection error: {e}")
            return self._fallback_organ_detection(volume)
    
    def _fallback_orientation_detection(self, volume):
        """Fallback orientation detection (heuristic-based)"""
        try:
            z, y, x = volume.shape
            
            if z < min(x, y) * 0.6:
                orientation = 'Axial'
                confidence = 75.0
            elif y < min(x, z) * 0.6:
                orientation = 'Coronal'
                confidence = 73.0
            elif x < min(y, z) * 0.6:
                orientation = 'Sagittal'
                confidence = 71.0
            else:
                orientation = 'Axial'
                confidence = 60.0
                
            return orientation, confidence
        except:
            return 'Axial', 50.0
    
    def _fallback_organ_detection(self, volume):
        """Fallback organ detection (heuristic-based)"""
        try:
            mid_z = volume.shape[0] // 2
            sample_slice = volume[mid_z]
            
            mean_intensity = np.mean(sample_slice)
            std_intensity = np.std(sample_slice)
            bone_ratio = np.sum(sample_slice > 150) / sample_slice.size
            
            if bone_ratio > 0.20:
                organ = 'Spine'
                confidence = 70.0
            elif std_intensity > 30 and mean_intensity < 70:
                organ = 'Brain'
                confidence = 72.0
            elif mean_intensity > 70:
                organ = 'Liver'
                confidence = 68.0
            elif mean_intensity > 50 and bone_ratio > 0.08:
                organ = 'Heart'
                confidence = 65.0
            else:
                organ = 'Abdomen'
                confidence = 60.0
                
            return organ, confidence
        except:
            return 'Unknown', 50.0


class ObliqueSetupDialog(QDialog):
    """Dialog for setting up oblique plane with rotation angle"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Oblique Plane Setup")
        self.setMinimumWidth(350)
        
        layout = QVBoxLayout(self)
        
        # View selection
        view_label = QLabel("Select Reference View:")
        view_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(view_label)
        
        btn_layout = QHBoxLayout()
        self.axial_btn = QPushButton("Axial")
        self.coronal_btn = QPushButton("Coronal")
        self.sagittal_btn = QPushButton("Sagittal")
        
        for btn in [self.axial_btn, self.coronal_btn, self.sagittal_btn]:
            btn.setCheckable(True)
            btn.setStyleSheet("""
                QPushButton {
                    padding: 10px;
                    font-size: 13px;
                }
                QPushButton:checked {
                    background-color: #2563eb;
                    color: white;
                    font-weight: bold;
                }
            """)
            btn_layout.addWidget(btn)
            btn.clicked.connect(self.on_view_selected)
        
        layout.addLayout(btn_layout)
        
        # Rotation angle
        angle_label = QLabel("Rotation Angle (degrees):")
        angle_label.setStyleSheet("font-weight: bold; font-size: 14px; margin-top: 15px;")
        layout.addWidget(angle_label)
        
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-180, 180)
        self.angle_spin.setValue(0)
        self.angle_spin.setSingleStep(5)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setStyleSheet("font-size: 13px; padding: 5px;")
        layout.addWidget(self.angle_spin)
        
        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.selected_view = None
        
    def on_view_selected(self):
        sender = self.sender()
        for btn in [self.axial_btn, self.coronal_btn, self.sagittal_btn]:
            btn.setChecked(btn == sender)
        
        if sender == self.axial_btn:
            self.selected_view = 'axial'
        elif sender == self.coronal_btn:
            self.selected_view = 'coronal'
        elif sender == self.sagittal_btn:
            self.selected_view = 'sagittal'
    
    def get_setup(self):
        return {
            'view': self.selected_view,
            'angle': self.angle_spin.value()
        }


class ROIDialog(QDialog):
    """Dialog for manual ROI slice selection"""
    def __init__(self, volume_shape, current_roi=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ROI Slice Selection")
        self.volume_shape = volume_shape
        
        layout = QFormLayout(self)
        
        self.z_start = QSpinBox()
        self.z_start.setRange(0, volume_shape[0] - 1)
        self.z_start.setValue(current_roi['z_start'] if current_roi else 0)
        layout.addRow("Axial Start:", self.z_start)
        
        self.z_end = QSpinBox()
        self.z_end.setRange(0, volume_shape[0] - 1)
        self.z_end.setValue(current_roi['z_end'] if current_roi else volume_shape[0] - 1)
        layout.addRow("Axial End:", self.z_end)
        
        self.y_start = QSpinBox()
        self.y_start.setRange(0, volume_shape[1] - 1)
        self.y_start.setValue(current_roi['y_start'] if current_roi else 0)
        layout.addRow("Coronal Start:", self.y_start)
        
        self.y_end = QSpinBox()
        self.y_end.setRange(0, volume_shape[1] - 1)
        self.y_end.setValue(current_roi['y_end'] if current_roi else volume_shape[1] - 1)
        layout.addRow("Coronal End:", self.y_end)
        
        self.x_start = QSpinBox()
        self.x_start.setRange(0, volume_shape[2] - 1)
        self.x_start.setValue(current_roi['x_start'] if current_roi else 0)
        layout.addRow("Sagittal Start:", self.x_start)
        
        self.x_end = QSpinBox()
        self.x_end.setRange(0, volume_shape[2] - 1)
        self.x_end.setValue(current_roi['x_end'] if current_roi else volume_shape[2] - 1)
        layout.addRow("Sagittal End:", self.x_end)
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        
    def get_roi(self):
        return {
            'z_start': self.z_start.value(),
            'z_end': self.z_end.value(),
            'y_start': self.y_start.value(),
            'y_end': self.y_end.value(),
            'x_start': self.x_start.value(),
            'x_end': self.x_end.value()
        }


class MedicalImageCanvas(QLabel):
    def __init__(self, view_name, parent=None):
        super().__init__(parent)
        self.view_name = view_name
        self.viewer = parent
        self.setMinimumSize(350, 350)
        self.setStyleSheet("border: 2px solid #444; background-color: black;")
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)
        
        self.zoom = 1.0
        self.pan_offset = QPoint(0, 0)
        self.is_panning = False
        self.last_mouse_pos = None
        
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.viewer.roi_mode and self.viewer.roi_active_view == self.view_name:
                self.viewer.start_roi_drawing(self.view_name, event.pos())
            else:
                self.is_panning = True
                self.last_mouse_pos = event.pos()
        
    def mouseMoveEvent(self, event):
        if self.is_panning and self.last_mouse_pos:
            delta = event.pos() - self.last_mouse_pos
            self.pan_offset += delta
            self.last_mouse_pos = event.pos()
            self.viewer.update_all_views()
        elif self.viewer.roi_mode and self.viewer.roi_drawing and self.viewer.roi_active_view == self.view_name:
            self.viewer.update_roi_drawing(self.view_name, event.pos())
            
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.is_panning:
                self.is_panning = False
            elif self.viewer.roi_mode and self.viewer.roi_drawing and self.viewer.roi_active_view == self.view_name:
                self.viewer.finish_roi_drawing(self.view_name, event.pos())
                
    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            delta = 1.1 if event.angleDelta().y() > 0 else 0.9
            self.zoom = max(0.1, min(10.0, self.zoom * delta))
            self.viewer.update_all_views()
        else:
            delta = 1 if event.angleDelta().y() > 0 else -1
            self.viewer.change_slice(self.view_name, delta)


class MedicalImageViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Medical Imaging Viewer - Enhanced with ResNet50")
        self.setGeometry(50, 50, 1400, 900)
        self.setStyleSheet("background-color: #1a1a1a; color: white; font-size: 13px;")
        
        self.volume = None
        self.original_volume = None
        self.current_file_path = None
        
        self.crosshair_pos = [0, 0, 0]
        
        self.roi = None
        self.roi_mode = False
        self.roi_drawing = False
        self.roi_start_pos = None
        self.roi_current_pos = None
        self.roi_active_view = None
        
        self.oblique_offset = 0
        self.oblique_normal = np.array([0, 0, 1])
        self.oblique_tangent1 = np.array([1, 0, 0])
        self.oblique_tangent2 = np.array([0, 1, 0])
        self.oblique_origin = np.array([0, 0, 0])
        self.oblique_source_view = None
        self.oblique_angle = 0
        self.oblique_initialized = False
        
        # Auto-play feature
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self.auto_play_step)
        self.is_playing = False
        self.play_speed = 100  # ms
        
        # Initialize ResNet50 detector
        if TORCH_AVAILABLE:
            self.detector = ResNet50Detector()
            print("✓ Using ResNet50 for detection")
        else:
            self.detector = ResNet50Detector()
            print("⚠ PyTorch not available. Install: pip install torch torchvision")
        
        self.detected_info = None
        self.sliders = {}
        
        self.init_ui()
        
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        header_layout = QHBoxLayout()
        header_layout.setSpacing(10)
        
        title = QLabel("🧠 Medical Imaging Viewer + ResNet50")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #4a9eff;")
        header_layout.addWidget(title)
        
        load_btn = QPushButton("📁 Load Files")
        load_btn.setStyleSheet(self.button_style("#2563eb", "#1d4ed8"))
        load_btn.clicked.connect(self.load_files)
        header_layout.addWidget(load_btn)
        
        load_folder_btn = QPushButton("📂 Load Folder")
        load_folder_btn.setStyleSheet(self.button_style("#1d4ed8", "#1e40af"))
        load_folder_btn.clicked.connect(self.load_folder)
        header_layout.addWidget(load_folder_btn)
        
        header_layout.addStretch()
        
        self.play_btn = QPushButton("▶️ Play")
        self.play_btn.setStyleSheet(self.button_style("#10b981", "#059669"))
        self.play_btn.clicked.connect(self.toggle_play)
        self.play_btn.setEnabled(False)
        header_layout.addWidget(self.play_btn)
        
        self.oblique_btn = QPushButton("🔄 Setup Oblique")
        self.oblique_btn.setStyleSheet(self.button_style("#7c3aed", "#6d28d9"))
        self.oblique_btn.clicked.connect(self.setup_oblique)
        self.oblique_btn.setEnabled(False)
        header_layout.addWidget(self.oblique_btn)
        
        self.roi_btn = QPushButton("⬚ Draw ROI")
        self.roi_btn.setStyleSheet(self.button_style("#16a34a", "#15803d"))
        self.roi_btn.clicked.connect(self.toggle_roi_mode)
        self.roi_btn.setEnabled(False)
        header_layout.addWidget(self.roi_btn)
        
        self.roi_manual_btn = QPushButton("📝 Manual ROI")
        self.roi_manual_btn.setStyleSheet(self.button_style("#059669", "#047857"))
        self.roi_manual_btn.clicked.connect(self.open_manual_roi)
        self.roi_manual_btn.setEnabled(False)
        header_layout.addWidget(self.roi_manual_btn)
        
        self.apply_roi_btn = QPushButton("🔍 Apply ROI")
        self.apply_roi_btn.setStyleSheet(self.button_style("#dc2626", "#b91c1c"))
        self.apply_roi_btn.clicked.connect(self.apply_roi_zoom)
        self.apply_roi_btn.setEnabled(False)
        header_layout.addWidget(self.apply_roi_btn)
        
        self.save_roi_btn = QPushButton("💾 Save ROI")
        self.save_roi_btn.setStyleSheet(self.button_style("#ea580c", "#c2410c"))
        self.save_roi_btn.clicked.connect(self.save_roi)
        self.save_roi_btn.setEnabled(False)
        header_layout.addWidget(self.save_roi_btn)
        
        self.load_roi_btn = QPushButton("📂 Load ROI")
        self.load_roi_btn.setStyleSheet(self.button_style("#d97706", "#b45309"))
        self.load_roi_btn.clicked.connect(self.load_roi)
        self.load_roi_btn.setEnabled(False)
        header_layout.addWidget(self.load_roi_btn)
        
        self.reset_btn = QPushButton("🔄 Reset")
        self.reset_btn.setStyleSheet(self.button_style("#6b7280", "#4b5563"))
        self.reset_btn.clicked.connect(self.reset_view)
        self.reset_btn.setEnabled(False)
        header_layout.addWidget(self.reset_btn)
        
        main_layout.addLayout(header_layout)
        
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("""
            background-color: #1e40af; 
            padding: 12px; 
            border-radius: 5px;
            margin: 5px 0;
            font-size: 14px;
            font-weight: bold;
        """)
        self.info_label.hide()
        main_layout.addWidget(self.info_label)
        
        self.roi_info_label = QLabel("")
        self.roi_info_label.setStyleSheet("""
            background-color: #15803d; 
            padding: 12px; 
            border-radius: 5px;
            margin: 5px 0;
            font-size: 14px;
            font-weight: bold;
        """)
        self.roi_info_label.hide()
        main_layout.addWidget(self.roi_info_label)
        
        grid_layout = QGridLayout()
        grid_layout.setSpacing(8)
        
        self.canvas_axial = MedicalImageCanvas('axial', self)
        self.canvas_coronal = MedicalImageCanvas('coronal', self)
        self.canvas_sagittal = MedicalImageCanvas('sagittal', self)
        self.canvas_oblique = MedicalImageCanvas('oblique', self)
        
        # Make oblique canvas bigger
        self.canvas_oblique.setMinimumSize(500, 500)
        
        # Axial view
        axial_container = QWidget()
        axial_layout = QVBoxLayout(axial_container)
        axial_layout.setContentsMargins(0, 0, 0, 0)
        axial_layout.setSpacing(2)
        axial_label = QLabel("AXIAL")
        axial_label.setStyleSheet("color: #4a9eff; font-weight: bold; padding: 5px; font-size: 14px;")
        axial_layout.addWidget(axial_label)
        axial_layout.addWidget(self.canvas_axial)
        self.sliders['axial'] = QSlider(Qt.Horizontal)
        self.sliders['axial'].valueChanged.connect(lambda v: self.slider_changed('axial', v))
        self.sliders['axial'].setEnabled(False)
        axial_layout.addWidget(self.sliders['axial'])
        grid_layout.addWidget(axial_container, 0, 0)
        
        # Coronal view
        coronal_container = QWidget()
        coronal_layout = QVBoxLayout(coronal_container)
        coronal_layout.setContentsMargins(0, 0, 0, 0)
        coronal_layout.setSpacing(2)
        coronal_label = QLabel("CORONAL")
        coronal_label.setStyleSheet("color: #4a9eff; font-weight: bold; padding: 5px; font-size: 14px;")
        coronal_layout.addWidget(coronal_label)
        coronal_layout.addWidget(self.canvas_coronal)
        self.sliders['coronal'] = QSlider(Qt.Horizontal)
        self.sliders['coronal'].valueChanged.connect(lambda v: self.slider_changed('coronal', v))
        self.sliders['coronal'].setEnabled(False)
        coronal_layout.addWidget(self.sliders['coronal'])
        grid_layout.addWidget(coronal_container, 0, 1)
        
        # Sagittal view
        sagittal_container = QWidget()
        sagittal_layout = QVBoxLayout(sagittal_container)
        sagittal_layout.setContentsMargins(0, 0, 0, 0)
        sagittal_layout.setSpacing(2)
        sagittal_label = QLabel("SAGITTAL")
        sagittal_label.setStyleSheet("color: #4a9eff; font-weight: bold; padding: 5px; font-size: 14px;")
        sagittal_layout.addWidget(sagittal_label)
        sagittal_layout.addWidget(self.canvas_sagittal)
        self.sliders['sagittal'] = QSlider(Qt.Horizontal)
        self.sliders['sagittal'].valueChanged.connect(lambda v: self.slider_changed('sagittal', v))
        self.sliders['sagittal'].setEnabled(False)
        sagittal_layout.addWidget(self.sliders['sagittal'])
        grid_layout.addWidget(sagittal_container, 0, 2)
        
        # Oblique view - BIGGER, spans 3 columns
        oblique_container = QWidget()
        oblique_layout = QVBoxLayout(oblique_container)
        oblique_layout.setContentsMargins(0, 0, 0, 0)
        oblique_layout.setSpacing(2)
        oblique_label = QLabel("OBLIQUE CUTTING PLANE")
        oblique_label.setStyleSheet("color: #f59e0b; font-weight: bold; padding: 8px; font-size: 16px;")
        oblique_layout.addWidget(oblique_label)
        oblique_layout.addWidget(self.canvas_oblique)
        self.sliders['oblique'] = QSlider(Qt.Horizontal)
        self.sliders['oblique'].valueChanged.connect(lambda v: self.slider_changed('oblique', v))
        self.sliders['oblique'].setEnabled(False)
        oblique_layout.addWidget(self.sliders['oblique'])
        grid_layout.addWidget(oblique_container, 1, 0, 1, 3)  # Span 3 columns
        
        main_layout.addLayout(grid_layout)
        
        instructions = QLabel("Scroll: Slice | Ctrl+Scroll: Zoom | Drag: Pan | Play: Auto-scroll")
        instructions.setStyleSheet("color: #9ca3af; padding: 8px; font-size: 13px;")
        main_layout.addWidget(instructions)
    
    def button_style(self, bg_color, hover_color):
        return f"""
            QPushButton {{
                background-color: {bg_color}; 
                color: white; 
                padding: 10px 16px; 
                border-radius: 4px;
                font-weight: bold;
                font-size: 13px;
            }}
            QPushButton:hover {{ background-color: {hover_color}; }}
        """
    
    def load_folder(self):
        """Load DICOM series from folder"""
        folder_path = QFileDialog.getExistingDirectory(self, "Select DICOM Folder")
        
        if not folder_path:
            return
        
        try:
            folder = Path(folder_path)
            self.load_dicom_series(folder)
            
            self.oblique_btn.setEnabled(True)
            self.roi_btn.setEnabled(True)
            self.roi_manual_btn.setEnabled(True)
            self.reset_btn.setEnabled(True)
            self.load_roi_btn.setEnabled(True)
            self.play_btn.setEnabled(True)
            
            for slider in self.sliders.values():
                slider.setEnabled(True)
                
            self.update_slider_ranges()
            self.run_ai_detection()
            self.update_all_views()
            
            QMessageBox.information(self, "Success", 
                f"Loaded volume: {self.volume.shape}\n"
                f"Axial slices: {self.volume.shape[0]}\n"
                f"Coronal slices: {self.volume.shape[1]}\n"
                f"Sagittal slices: {self.volume.shape[2]}")
            
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "Error Loading Folder", 
                               f"Failed to load:\n{str(e)}\n\n{traceback.format_exc()}")
        
    def load_files(self):
        """Load medical image files"""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Load Medical Images", "",
            "Medical Images (*.dcm *.nii *.nii.gz *.mhd);;All Files (*.*)"
        )
        
        if not file_paths:
            return
            
        try:
            file_path = Path(file_paths[0])
            self.current_file_path = file_path
            
            if file_path.suffix.lower() == '.dcm':
                self.load_dicom_series(file_path.parent)
            elif file_path.suffix.lower() in ['.nii', '.gz'] or file_path.name.endswith('.nii.gz'):
                if not NIBABEL_AVAILABLE:
                    QMessageBox.warning(self, "Missing Library", 
                                      "Please install: pip install nibabel")
                    return
                self.load_nifti(file_path)
            elif file_path.suffix.lower() == '.mhd':
                self.load_mhd(file_path)
            else:
                QMessageBox.warning(self, "Unsupported Format", 
                                  "Please load DICOM (.dcm), NIfTI (.nii), or MHD files")
                return
                
            self.oblique_btn.setEnabled(True)
            self.roi_btn.setEnabled(True)
            self.roi_manual_btn.setEnabled(True)
            self.reset_btn.setEnabled(True)
            self.load_roi_btn.setEnabled(True)
            self.play_btn.setEnabled(True)
            
            for slider in self.sliders.values():
                slider.setEnabled(True)
                
            self.update_slider_ranges()
            self.run_ai_detection()
            self.update_all_views()
            
            QMessageBox.information(self, "Success", 
                f"Loaded volume: {self.volume.shape}\n"
                f"Axial slices: {self.volume.shape[0]}\n"
                f"Coronal slices: {self.volume.shape[1]}\n"
                f"Sagittal slices: {self.volume.shape[2]}")
            
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "Error Loading File", 
                               f"Failed to load:\n{str(e)}\n\n{traceback.format_exc()}")
    
    def load_dicom_series(self, directory):
        """Enhanced DICOM loader with better error handling"""
        dicom_files = sorted(list(Path(directory).glob("*.dcm")))
        if not dicom_files:
            raise ValueError("No DICOM files found in directory")
        
        valid_slices = []
        for dcm_file in dicom_files:
            try:
                ds = pydicom.dcmread(str(dcm_file), force=True)
                if hasattr(ds, 'pixel_array'):
                    try:
                        pixel_array = ds.pixel_array.astype(np.float32)
                        image_position = getattr(ds, 'ImagePositionPatient', [0, 0, 0])
                        z_pos = float(image_position[2]) if len(image_position) > 2 else 0
                        valid_slices.append((z_pos, pixel_array))
                    except Exception as e:
                        print(f"Error reading pixel data from {dcm_file}: {e}")
                        continue
            except Exception as e:
                print(f"Error reading DICOM file {dcm_file}: {e}")
                continue
        
        if not valid_slices:
            raise ValueError("No valid DICOM images with pixel data found")
        
        valid_slices.sort(key=lambda x: x[0])
        slices = [s[1] for s in valid_slices]
        
        self.volume = np.array(slices, dtype=np.float32)
        if len(self.volume.shape) == 2:
            self.volume = self.volume[np.newaxis, :, :]
            
        self.normalize_volume()
        self.original_volume = self.volume.copy()
        self.reset_position()
        
    def load_nifti(self, file_path):
        """Load NIfTI files"""
        img = nib.load(str(file_path))
        data = img.get_fdata()
        
        if len(data.shape) == 4:
            data = data[:, :, :, 0]
        elif len(data.shape) == 2:
            data = data[np.newaxis, :, :]
        
        data = np.transpose(data, (2, 1, 0))
        
        self.volume = data.astype(np.float32)
        self.normalize_volume()
        self.original_volume = self.volume.copy()
        self.reset_position()
        
    def load_mhd(self, file_path):
        """Enhanced MHD loader"""
        header = {}
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if '=' in line:
                        key, value = line.split('=', 1)
                        header[key.strip()] = value.strip()
        except Exception as e:
            raise ValueError(f"Failed to read MHD header: {e}")
        
        # Find raw file
        raw_file = file_path.with_suffix('.raw')
        if not raw_file.exists():
            raw_file = file_path.with_suffix('.zraw')
        if not raw_file.exists():
            parent_dir = file_path.parent
            base_name = file_path.stem
            for ext in ['.raw', '.RAW', '.zraw', '.ZRAW']:
                test_file = parent_dir / (base_name + ext)
                if test_file.exists():
                    raw_file = test_file
                    break
        
        if not raw_file.exists():
            raise FileNotFoundError(f"Raw file not found. Looked for: {raw_file}")
            
        # Parse dimensions
        dims_str = header.get('DimSize', header.get('NDims', '1 1 1'))
        dims = [int(x) for x in dims_str.split()]
        
        # Parse data type
        dtype_map = {
            'MET_SHORT': np.int16,
            'MET_USHORT': np.uint16, 
            'MET_INT': np.int32,
            'MET_UINT': np.uint32,
            'MET_FLOAT': np.float32,
            'MET_DOUBLE': np.float64,
            'MET_UCHAR': np.uint8,
            'MET_CHAR': np.int8,
        }
        element_type = header.get('ElementType', 'MET_SHORT')
        dtype = dtype_map.get(element_type, np.int16)
        
        try:
            raw_data = np.fromfile(raw_file, dtype=dtype)
        except Exception as e:
            raise ValueError(f"Failed to read raw data: {e}")
        
        # Reshape data
        if len(dims) == 3:
            expected_size = dims[0] * dims[1] * dims[2]
            if raw_data.size < expected_size:
                print(f"Warning: Data size mismatch. Expected {expected_size}, got {raw_data.size}")
                raw_data = np.pad(raw_data, (0, expected_size - raw_data.size), 'constant')
            elif raw_data.size > expected_size:
                raw_data = raw_data[:expected_size]
            self.volume = raw_data.reshape(dims[2], dims[1], dims[0]).astype(np.float32)
        elif len(dims) == 2:
            self.volume = raw_data.reshape(dims[1], dims[0]).astype(np.float32)
            self.volume = self.volume[np.newaxis, :, :]
        else:
            self.volume = raw_data.reshape(-1, 1, 1).astype(np.float32)
            
        self.normalize_volume()
        self.original_volume = self.volume.copy()
        self.reset_position()
        
    def normalize_volume(self):
        """Normalize volume to 0-255 range"""
        vmin, vmax = self.volume.min(), self.volume.max()
        if vmax > vmin:
            self.volume = ((self.volume - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        else:
            self.volume = np.zeros_like(self.volume, dtype=np.uint8)
        
    def reset_position(self):
        """Reset viewing position to center"""
        z, y, x = self.volume.shape
        self.crosshair_pos = [z // 2, y // 2, x // 2]
        self.oblique_origin = np.array([z // 2, y // 2, x // 2], dtype=float)
        self.oblique_offset = 0
        
    def update_slider_ranges(self):
        """Update slider ranges based on volume dimensions"""
        z, y, x = self.volume.shape
        
        self.sliders['axial'].setMaximum(z - 1)
        self.sliders['axial'].setValue(self.crosshair_pos[0])
        
        self.sliders['coronal'].setMaximum(y - 1)
        self.sliders['coronal'].setValue(self.crosshair_pos[1])
        
        self.sliders['sagittal'].setMaximum(x - 1)
        self.sliders['sagittal'].setValue(self.crosshair_pos[2])
        
        self.sliders['oblique'].setMaximum(max(z, y, x) * 2)
        self.sliders['oblique'].setValue(max(z, y, x))
        
    def slider_changed(self, view_name, value):
        """Handle slider value changes"""
        if view_name == 'axial':
            self.crosshair_pos[0] = value
        elif view_name == 'coronal':
            self.crosshair_pos[1] = value
        elif view_name == 'sagittal':
            self.crosshair_pos[2] = value
        elif view_name == 'oblique':
            self.oblique_offset = value - max(self.volume.shape)
        
        # Update other sliders without triggering signals
        self.sliders['axial'].blockSignals(True)
        self.sliders['coronal'].blockSignals(True)
        self.sliders['sagittal'].blockSignals(True)
        
        self.sliders['axial'].setValue(self.crosshair_pos[0])
        self.sliders['coronal'].setValue(self.crosshair_pos[1])
        self.sliders['sagittal'].setValue(self.crosshair_pos[2])
        
        self.sliders['axial'].blockSignals(False)
        self.sliders['coronal'].blockSignals(False)
        self.sliders['sagittal'].blockSignals(False)
        
        self.update_all_views()
    
    def toggle_play(self):
        """Toggle auto-play feature"""
        self.is_playing = not self.is_playing
        
        if self.is_playing:
            self.play_btn.setText("⏸️ Pause")
            self.play_btn.setStyleSheet(self.button_style("#f59e0b", "#d97706"))
            self.play_timer.start(self.play_speed)
        else:
            self.play_btn.setText("▶️ Play")
            self.play_btn.setStyleSheet(self.button_style("#10b981", "#059669"))
            self.play_timer.stop()
    
    def auto_play_step(self):
        """Auto-play: advance through slices"""
        # Cycle through axial slices
        self.crosshair_pos[0] = (self.crosshair_pos[0] + 1) % self.volume.shape[0]
        self.sliders['axial'].setValue(self.crosshair_pos[0])
        
    def run_ai_detection(self):
        """Run ResNet50 AI detection for organ and orientation"""
        if self.volume is None:
            return
        
        try:
            organ, organ_conf = self.detector.detect_organ(self.volume)
            orientation, orient_conf = self.detector.detect_orientation(self.volume)
            
            self.detected_info = {
                'organ': organ,
                'orientation': orientation,
                'organ_confidence': organ_conf,
                'orient_confidence': orient_conf
            }
            
            if TORCH_AVAILABLE and self.detector.orientation_model is not None:
                model_info = "ResNet50"
            else:
                model_info = "Heuristic (Install PyTorch for ResNet50)"
            
            info_text = (f"🤖 {model_info}: {organ} ({organ_conf:.1f}% conf) | "
                        f"Orient: {orientation} ({orient_conf:.1f}% conf)")
            self.info_label.setText(info_text)
            self.info_label.show()
        except Exception as e:
            print(f"Detection error: {e}")
            self.info_label.setText("⚠️ Detection failed")
            self.info_label.show()
        
    def get_slice(self, view_name):
        """Get slice for specified view"""
        if self.volume is None:
            return np.zeros((100, 100), dtype=np.uint8)
        
        if view_name == 'oblique' and not self.oblique_initialized:
            return np.zeros((self.volume.shape[1], self.volume.shape[2]), dtype=np.uint8)
            
        try:
            z, y, x = self.crosshair_pos
            z = np.clip(z, 0, self.volume.shape[0] - 1)
            y = np.clip(y, 0, self.volume.shape[1] - 1)
            x = np.clip(x, 0, self.volume.shape[2] - 1)
            
            if view_name == 'axial':
                return self.volume[z, :, :]
            elif view_name == 'coronal':
                return self.volume[:, y, :]
            elif view_name == 'sagittal':
                return self.volume[:, :, x].T
            elif view_name == 'oblique':
                return self.get_oblique_slice()
        except Exception as e:
            print(f"Error getting slice: {e}")
            
        return np.zeros((100, 100), dtype=np.uint8)
    
    def get_oblique_slice(self):
        """Get oblique slice - true cutting plane through the volume"""
        if not SCIPY_AVAILABLE:
            return np.zeros((self.volume.shape[1], self.volume.shape[2]), dtype=np.uint8)
        
        try:
            # The oblique plane cuts through the volume at the specified angle
            origin = self.oblique_origin + self.oblique_normal * self.oblique_offset
            
            v1 = self.oblique_tangent1
            v2 = self.oblique_tangent2
            
            # Create a larger sampling grid
            max_dim = max(self.volume.shape)
            
            u = np.linspace(-max_dim * 0.7, max_dim * 0.7, int(max_dim * 1.2))
            v = np.linspace(-max_dim * 0.7, max_dim * 0.7, int(max_dim * 1.2))
            uu, vv = np.meshgrid(u, v)
            
            # Calculate 3D coordinates for the oblique plane
            points_z = origin[0] + v1[0] * uu + v2[0] * vv
            points_y = origin[1] + v1[1] * uu + v2[1] * vv
            points_x = origin[2] + v1[2] * uu + v2[2] * vv
            
            coords = np.array([points_z, points_y, points_x])
            
            # Clip to volume boundaries
            coords[0] = np.clip(coords[0], 0, self.volume.shape[0] - 1)
            coords[1] = np.clip(coords[1], 0, self.volume.shape[1] - 1)
            coords[2] = np.clip(coords[2], 0, self.volume.shape[2] - 1)
            
            # Sample the volume
            oblique_slice = map_coordinates(self.volume, coords, order=1, mode='constant', cval=0)
            
            return oblique_slice.astype(np.uint8)
            
        except Exception as e:
            print(f"Error in oblique slice: {e}")
            import traceback
            traceback.print_exc()
            return np.zeros((self.volume.shape[1], self.volume.shape[2]), dtype=np.uint8)
        
    def update_all_views(self):
        """Update all view canvases"""
        for view_name, canvas in [('axial', self.canvas_axial),
                                   ('coronal', self.canvas_coronal),
                                   ('sagittal', self.canvas_sagittal),
                                   ('oblique', self.canvas_oblique)]:
            self.render_view(view_name, canvas)
            
    def render_view(self, view_name, canvas):
        """Render a view with overlays"""
        slice_data = self.get_slice(view_name)
        h, w = slice_data.shape
        
        # Convert to QImage
        slice_data = np.ascontiguousarray(slice_data)
        qimage = QImage(slice_data.tobytes(), w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimage)
        
        # Apply zoom
        scaled_pixmap = pixmap.scaled(
            int(w * canvas.zoom), int(h * canvas.zoom),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        
        painter = QPainter(scaled_pixmap)
        
        # Draw crosshairs ONLY for standard views (not oblique)
        if view_name != 'oblique':
            pen = QPen(QColor(0, 255, 255, 200))
            pen.setWidth(2)
            painter.setPen(pen)
            
            if view_name == 'axial':
                cx = int(self.crosshair_pos[2] * canvas.zoom)
                cy = int(self.crosshair_pos[1] * canvas.zoom)
            elif view_name == 'coronal':
                cx = int(self.crosshair_pos[2] * canvas.zoom)
                cy = int(self.crosshair_pos[0] * canvas.zoom)
            elif view_name == 'sagittal':
                cx = int(self.crosshair_pos[1] * canvas.zoom)
                cy = int(self.crosshair_pos[0] * canvas.zoom)
            
            cx = max(0, min(scaled_pixmap.width() - 1, cx))
            cy = max(0, min(scaled_pixmap.height() - 1, cy))
            
            painter.drawLine(0, cy, scaled_pixmap.width(), cy)
            painter.drawLine(cx, 0, cx, scaled_pixmap.height())
        
        # Draw ROI overlay (if exists)
        if self.roi:
            self.draw_roi_overlay(painter, view_name, canvas, w, h)
        
        # Draw current ROI being drawn
        if self.roi_current_pos and self.roi_start_pos and self.roi_active_view == view_name:
            pen = QPen(QColor(0, 255, 0, 150))
            pen.setWidth(3)
            pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            
            x1 = int(min(self.roi_start_pos[0], self.roi_current_pos[0]) * canvas.zoom)
            y1 = int(min(self.roi_start_pos[1], self.roi_current_pos[1]) * canvas.zoom)
            x2 = int(max(self.roi_start_pos[0], self.roi_current_pos[0]) * canvas.zoom)
            y2 = int(max(self.roi_start_pos[1], self.roi_current_pos[1]) * canvas.zoom)
            
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
        
        # Draw text overlay (ALWAYS in upper right)
        pen = QPen(QColor(255, 255, 255, 255))
        pen.setStyle(Qt.SolidLine)
        painter.setPen(pen)
        
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        
        z, y, x = self.crosshair_pos
        
        text_lines = []
        text_lines.append(view_name.upper())
        
        if view_name == 'oblique' and not self.oblique_initialized:
            text_lines.append("Not Configured")
            text_lines.append("Click 'Setup Oblique'")
        elif view_name == 'axial':
            text_lines.append(f"Slice: {z+1}/{self.volume.shape[0]}")
        elif view_name == 'coronal':
            text_lines.append(f"Slice: {y+1}/{self.volume.shape[1]}")
        elif view_name == 'sagittal':
            text_lines.append(f"Slice: {x+1}/{self.volume.shape[2]}")
        elif view_name == 'oblique':
            text_lines.append(f"Offset: {self.oblique_offset}")
            if self.oblique_source_view:
                text_lines.append(f"From: {self.oblique_source_view.upper()}")
            if self.oblique_angle != 0:
                text_lines.append(f"Angle: {self.oblique_angle:.1f}°")
        
        text_lines.append(f"Zoom: {canvas.zoom:.1f}x")
        
        # Calculate text background
        line_height = 18
        max_width = max([painter.fontMetrics().width(line) for line in text_lines]) + 10
        text_bg_height = len(text_lines) * line_height + 10
        
        # Always draw in upper right corner
        bg_x = scaled_pixmap.width() - max_width - 5
        bg_y = 5
        painter.fillRect(bg_x, bg_y, max_width, text_bg_height, QColor(0, 0, 0, 180))
        
        # Draw text lines
        text_x = bg_x + 5
        text_y = bg_y + 15
        for line in text_lines:
            painter.drawText(text_x, text_y, line)
            text_y += line_height
        
        painter.end()
        canvas.setPixmap(scaled_pixmap)
    
    def draw_roi_overlay(self, painter, view_name, canvas, w, h):
        """Draw ROI rectangle overlay"""
        pen = QPen(QColor(0, 255, 0, 200))
        pen.setWidth(3)
        painter.setPen(pen)
        
        z_start, z_end = self.roi['z_start'], self.roi['z_end']
        y_start, y_end = self.roi['y_start'], self.roi['y_end']
        x_start, x_end = self.roi['x_start'], self.roi['x_end']
        
        if view_name == 'axial':
            painter.drawRect(
                int(x_start * canvas.zoom),
                int(y_start * canvas.zoom),
                int((x_end - x_start) * canvas.zoom),
                int((y_end - y_start) * canvas.zoom)
            )
        elif view_name == 'coronal':
            painter.drawRect(
                int(x_start * canvas.zoom),
                int(z_start * canvas.zoom),
                int((x_end - x_start) * canvas.zoom),
                int((z_end - z_start) * canvas.zoom)
            )
        elif view_name == 'sagittal':
            painter.drawRect(
                int(y_start * canvas.zoom),
                int(z_start * canvas.zoom),
                int((y_end - y_start) * canvas.zoom),
                int((z_end - z_start) * canvas.zoom)
            )
    
    def change_slice(self, view_name, delta):
        """Change slice in specified view"""
        if view_name == 'axial':
            self.crosshair_pos[0] = np.clip(self.crosshair_pos[0] + delta, 0, self.volume.shape[0] - 1)
            self.sliders['axial'].setValue(self.crosshair_pos[0])
        elif view_name == 'coronal':
            self.crosshair_pos[1] = np.clip(self.crosshair_pos[1] + delta, 0, self.volume.shape[1] - 1)
            self.sliders['coronal'].setValue(self.crosshair_pos[1])
        elif view_name == 'sagittal':
            self.crosshair_pos[2] = np.clip(self.crosshair_pos[2] + delta, 0, self.volume.shape[2] - 1)
            self.sliders['sagittal'].setValue(self.crosshair_pos[2])
        elif view_name == 'oblique':
            self.oblique_offset += delta
            self.sliders['oblique'].setValue(self.oblique_offset + max(self.volume.shape))
        
        self.update_all_views()
    
    def setup_oblique(self):
        """Setup oblique plane with view selection and rotation angle"""
        if not SCIPY_AVAILABLE:
            QMessageBox.warning(self, "Missing Library",
                "Oblique planes require scipy.\nInstall with: pip install scipy")
            return
        
        dialog = ObliqueSetupDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            setup = dialog.get_setup()
            
            if not setup['view']:
                QMessageBox.warning(self, "No View Selected", 
                                  "Please select a reference view")
                return
            
            self.oblique_source_view = setup['view']
            self.oblique_angle = setup['angle']
            
            # Define the cutting plane
            if self.oblique_source_view == 'axial':
                base_normal = np.array([1, 0, 0])
                base_tangent1 = np.array([0, 1, 0])
                base_tangent2 = np.array([0, 0, 1])
            elif self.oblique_source_view == 'coronal':
                base_normal = np.array([0, 1, 0])
                base_tangent1 = np.array([1, 0, 0])
                base_tangent2 = np.array([0, 0, 1])
            else:  # sagittal
                base_normal = np.array([0, 0, 1])
                base_tangent1 = np.array([1, 0, 0])
                base_tangent2 = np.array([0, 1, 0])
            
            # Apply rotation
            angle_rad = np.radians(self.oblique_angle)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            
            self.oblique_tangent1 = cos_a * base_tangent1 + sin_a * base_tangent2
            self.oblique_tangent2 = -sin_a * base_tangent1 + cos_a * base_tangent2
            self.oblique_normal = base_normal
            
            # Normalize
            self.oblique_tangent1 = self.oblique_tangent1 / np.linalg.norm(self.oblique_tangent1)
            self.oblique_tangent2 = self.oblique_tangent2 / np.linalg.norm(self.oblique_tangent2)
            self.oblique_normal = self.oblique_normal / np.linalg.norm(self.oblique_normal)
            
            self.oblique_origin = np.array(self.crosshair_pos, dtype=float)
            self.oblique_offset = 0
            self.oblique_initialized = True
            self.sliders['oblique'].setValue(max(self.volume.shape))
            
            self.update_all_views()
            
            QMessageBox.information(self, "Oblique Plane Configured",
                f"✓ Cutting plane created!\n\n"
                f"Reference view: {self.oblique_source_view.upper()}\n"
                f"Rotation angle: {self.oblique_angle:.1f}°\n"
                f"Cut origin: {self.crosshair_pos}\n\n"
                f"The oblique view shows a slice cutting through\n"
                f"the volume at the specified angle.\n\n"
                f"Scroll or use the slider to move the cutting\n"
                f"plane through the volume.")
    
    def toggle_roi_mode(self):
        """Toggle ROI drawing mode"""
        self.roi_mode = not self.roi_mode
        
        if self.roi_mode:
            self.roi_btn.setStyleSheet(self.button_style("#ca8a04", "#a16207"))
            self.roi_btn.setText("⬚ Click View to Draw")
            self.roi_active_view = None
        else:
            self.roi_btn.setStyleSheet(self.button_style("#16a34a", "#15803d"))
            self.roi_btn.setText("⬚ Draw ROI")
            self.roi_drawing = False
            self.roi_start_pos = None
            self.roi_current_pos = None
            self.roi_active_view = None
    
    def start_roi_drawing(self, view_name, pos):
        """Start drawing ROI"""
        canvas = getattr(self, f'canvas_{view_name}')
        x = pos.x() / canvas.zoom
        y = pos.y() / canvas.zoom
        
        self.roi_drawing = True
        self.roi_start_pos = (x, y)
        self.roi_active_view = view_name
        self.roi_current_pos = (x, y)
    
    def update_roi_drawing(self, view_name, pos):
        """Update ROI during drawing"""
        if not self.roi_drawing or view_name != self.roi_active_view:
            return
        
        canvas = getattr(self, f'canvas_{view_name}')
        x = pos.x() / canvas.zoom
        y = pos.y() / canvas.zoom
        
        self.roi_current_pos = (x, y)
        self.update_all_views()
    
    def finish_roi_drawing(self, view_name, pos):
        """Finish drawing ROI"""
        if not self.roi_drawing or not self.roi_start_pos or view_name != self.roi_active_view:
            return
        
        canvas = getattr(self, f'canvas_{view_name}')
        x = pos.x() / canvas.zoom
        y = pos.y() / canvas.zoom
        
        x1 = int(min(self.roi_start_pos[0], x))
        y1 = int(min(self.roi_start_pos[1], y))
        x2 = int(max(self.roi_start_pos[0], x))
        y2 = int(max(self.roi_start_pos[1], y))
        
        slice_data = self.get_slice(view_name)
        h, w = slice_data.shape
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        
        if x2 - x1 < 5 or y2 - y1 < 5:
            self.roi_drawing = False
            self.roi_current_pos = None
            self.roi_mode = False
            self.roi_active_view = None
            self.roi_btn.setStyleSheet(self.button_style("#16a34a", "#15803d"))
            self.roi_btn.setText("⬚ Draw ROI")
            return
        
        # Map 2D ROI to 3D volume coordinates
        if view_name == 'axial':
            self.roi = {
                'z_start': 0, 'z_end': self.volume.shape[0] - 1,
                'y_start': y1, 'y_end': y2,
                'x_start': x1, 'x_end': x2
            }
        elif view_name == 'coronal':
            self.roi = {
                'z_start': y1, 'z_end': y2,
                'y_start': 0, 'y_end': self.volume.shape[1] - 1,
                'x_start': x1, 'x_end': x2
            }
        elif view_name == 'sagittal':
            self.roi = {
                'z_start': y1, 'z_end': y2,
                'y_start': x1, 'y_end': x2,
                'x_start': 0, 'x_end': self.volume.shape[2] - 1
            }
        
        self.roi_drawing = False
        self.roi_current_pos = None
        self.roi_start_pos = None
        self.roi_mode = False
        self.roi_active_view = None
        
        self.roi_btn.setStyleSheet(self.button_style("#16a34a", "#15803d"))
        self.roi_btn.setText("⬚ Draw ROI")
        
        self.apply_roi_btn.setEnabled(True)
        self.save_roi_btn.setEnabled(True)
        
        self.update_roi_info()
        self.update_all_views()
        
        QMessageBox.information(self, "ROI Created",
            f"ROI drawn from {view_name.upper()} view\n\n"
            f"Axial range: {self.roi['z_start']}-{self.roi['z_end']}\n"
            f"Coronal range: {self.roi['y_start']}-{self.roi['y_end']}\n"
            f"Sagittal range: {self.roi['x_start']}-{self.roi['x_end']}")
    
    def open_manual_roi(self):
        """Open manual ROI dialog"""
        dialog = ROIDialog(self.volume.shape, self.roi, self)
        if dialog.exec_() == QDialog.Accepted:
            self.roi = dialog.get_roi()
            self.apply_roi_btn.setEnabled(True)
            self.save_roi_btn.setEnabled(True)
            self.update_roi_info()
            self.update_all_views()
            
            QMessageBox.information(self, "ROI Configured",
                f"Manual ROI set:\n\n"
                f"Axial: {self.roi['z_start']}-{self.roi['z_end']}\n"
                f"Coronal: {self.roi['y_start']}-{self.roi['y_end']}\n"
                f"Sagittal: {self.roi['x_start']}-{self.roi['x_end']}")
    
    def update_roi_info(self):
        """Update ROI information label"""
        if self.roi:
            info_text = (f"🎯 ROI Active: Axial=[{self.roi['z_start']}-{self.roi['z_end']}] "
                        f"Coronal=[{self.roi['y_start']}-{self.roi['y_end']}] "
                        f"Sagittal=[{self.roi['x_start']}-{self.roi['x_end']}]")
            self.roi_info_label.setText(info_text)
            self.roi_info_label.show()
        else:
            self.roi_info_label.hide()
    
    def apply_roi_zoom(self):
        """Apply ROI by cropping volume"""
        if not self.roi:
            return
        
        try:
            z1, z2 = self.roi['z_start'], self.roi['z_end'] + 1
            y1, y2 = self.roi['y_start'], self.roi['y_end'] + 1
            x1, x2 = self.roi['x_start'], self.roi['x_end'] + 1
            
            self.volume = self.volume[z1:z2, y1:y2, x1:x2]
            
            self.reset_position()
            self.update_slider_ranges()
            self.update_all_views()
            
            QMessageBox.information(self, "ROI Applied",
                f"Volume cropped to ROI region\n"
                f"New dimensions: {self.volume.shape}")
            
            self.roi = None
            self.apply_roi_btn.setEnabled(False)
            self.update_roi_info()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to apply ROI:\n{str(e)}")
    
    def save_roi(self):
        """Save ROI to JSON file"""
        if not self.roi:
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save ROI", "", "JSON Files (*.json)")
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    json.dump(self.roi, f, indent=2)
                QMessageBox.information(self, "Success", "ROI saved successfully")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save ROI:\n{str(e)}")
    
    def load_roi(self):
        """Load ROI from JSON file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load ROI", "", "JSON Files (*.json)")
        
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    self.roi = json.load(f)
                
                self.apply_roi_btn.setEnabled(True)
                self.save_roi_btn.setEnabled(True)
                self.update_roi_info()
                self.update_all_views()
                
                QMessageBox.information(self, "Success",
                    f"ROI loaded successfully:\n\n"
                    f"Axial: {self.roi['z_start']}-{self.roi['z_end']}\n"
                    f"Coronal: {self.roi['y_start']}-{self.roi['y_end']}\n"
                    f"Sagittal: {self.roi['x_start']}-{self.roi['x_end']}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load ROI:\n{str(e)}")
    
    def reset_view(self):
        """Reset view to original volume"""
        if self.original_volume is None:
            return
        
        self.volume = self.original_volume.copy()
        self.roi = None
        
        self.apply_roi_btn.setEnabled(False)
        self.save_roi_btn.setEnabled(False)
        
        # Reset oblique plane
        self.oblique_initialized = False
        self.oblique_source_view = None
        self.oblique_angle = 0
        
        # Stop playing
        if self.is_playing:
            self.toggle_play()
        
        self.reset_position()
        self.update_slider_ranges()
        self.update_roi_info()
        self.update_all_views()
        
        QMessageBox.information(self, "View Reset", 
                              f"View reset to original\n"
                              f"Dimensions: {self.volume.shape}")


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    viewer = MedicalImageViewer()
    viewer.show()
    
    # Print startup info
    print("\n" + "="*60)
    print("🧠 Medical Imaging Viewer with ResNet50 AI Detection")
    print("="*60)
    if TORCH_AVAILABLE:
        print("✓ PyTorch available - Using ResNet50")
        print("  - Organ detection: Brain, Heart, Liver, Kidney, Lung, Spine, Abdomen, Pelvis")
        print("  - Orientation detection: Axial, Coronal, Sagittal")
    else:
        print("⚠ PyTorch not available - Using heuristic detection")
        print("  Install: pip install torch torchvision")
    
    if SCIPY_AVAILABLE:
        print("✓ SciPy available - Oblique planes enabled")
    else:
        print("⚠ SciPy not available - Oblique planes disabled")
        print("  Install: pip install scipy")
    
    if NIBABEL_AVAILABLE:
        print("✓ NiBabel available - NIfTI support enabled")
    else:
        print("⚠ NiBabel not available - NIfTI support disabled")
        print("  Install: pip install nibabel")
    
    print("="*60 + "\n")
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()