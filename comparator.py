import os
import glob
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou, ap_per_class
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
from sklearn.metrics import classification_report


class Comparator():
    def __init__(self,gt_dir,pred_dir,class_names = None):
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.class_names = class_names
        

    def read_class_id(self,txt_path):
        """Read .txt containing yolo labels and return class id

        Args:
            txt_path (str): .txt path

        Returns:
            ndarray: Numpy array containing all read labels in YoLo format
        """
        boxes = []
        with open(txt_path, 'r') as f:
            for line in f.readlines():
                parts = list(map(float, line.strip().split()))

                boxes.append(parts[0])

                
        return np.array(boxes)


    def evaluate(self):
        """Perform the comparison between all the .txt in ground truth folder and prediction folder

        Args:
            gt_dir (str): Ground truth folder path 
            pred_dir (str): Prediction folder path
            class_names (List[str], optional): List containing class names. Defaults to None.
            iou_thresholds (ndarray, optional): Array containing iou thresholds. Defaults to np.linspace(0.5, 0.95, 10).
        """
        stats = []
        y_true_all = []
        y_pred_all = []

        gt_files = glob.glob(os.path.join(self.gt_dir, '*.txt'))
        print(f"Found {len(gt_files)} ground truth files.")

        for label_path in tqdm(gt_files):
            img_id = os.path.basename(label_path)
            pred_path = os.path.join(self.pred_dir, img_id)

            gt_class_id = self.read_class_id(label_path)
            if len(gt_class_id) == 0:
                continue

            if not os.path.exists(pred_path):
                pred_class_id = [4,4,4,4]
            else:
                pred_class_id = self.read_class_id(pred_path)
        
            y_pred_all.extend(pred_class_id)
            y_true_all.extend( gt_class_id) 
            
        if y_true_all and y_pred_all:
            cm = confusion_matrix(y_true_all, y_pred_all,normalize="pred")
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.class_names)
            disp.plot(xticks_rotation=45, cmap='Blues')
            plt.title("Confusion Matrix")
            plt.tight_layout()
            plt.show()
            print(classification_report(y_true_all,y_pred_all))
        else:
            print("Not enough data for confusion matrix.")
