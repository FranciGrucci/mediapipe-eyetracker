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
from sklearn.metrics import mean_squared_error
import time
class Comparator():
    def __init__(self,gt_dir,pred_dir,class_names = None):
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.class_names = class_names
        
    def bbox_to_center(self, bboxes):
        """Return the center of the bounding box

        Args:
            bbox (List[float]): List of bounding box values

        Returns:
            (x,y): center coordinates    
        """
        centers = []
        #print("\n BOXES",bboxes)
        for bbox in bboxes:
            if bbox:
                x_min, y_min, width, height = bbox
                #print(bbox)
                x_center = x_min + width / 2
                y_center = y_min + height / 2
                centers.append([x_center,y_center])
            else:
                centers.append(False)
        #print("\n CENTERS",centers)
        #time.sleep(4)
        return centers

    def read_class_id(self,txt_path):
        """Read .txt containing yolo labels and return class id

        Args:
            txt_path (str): .txt path

        Returns:
            ndarray: Numpy array containing all read labels in YoLo format
        """
        boxes = []
        classes = []
        with open(txt_path, 'r') as f:
            for line in f.readlines():
                parts = list(map(float, line.strip().split()))
                class_id = parts[0]
                classes.append(class_id)
                if(class_id ==4):
                    boxes.append(False)
                else:
                    if class_id%2==0:
                        boxes.append(parts[1:])
                    else:
                        boxes.append(False)

        if(not len(boxes) == 4):
            print(txt_path)
        return np.array(classes),boxes


    def evaluate(self):
        """Perform the comparison between all the .txt in ground truth folder and prediction folder

        Args:
            gt_dir (str): Ground truth folder path 
            pred_dir (str): Prediction folder path
            class_names (List[str], optional): List containing class names. Defaults to None.
            iou_thresholds (ndarray, optional): Array containing iou thresholds. Defaults to np.linspace(0.5, 0.95, 10).
        """
        stats = []
        left_missed = 0
        right_missed = 0
        y_true_all = []
        y_pred_all = []

        box_true_all = []
        box_pred_all = []

        box_true_left = []
        box_pred_left = []
        
        box_true_right = []
        box_pred_right = []

        skip_computation = False
        gt_files = glob.glob(os.path.join(self.gt_dir, '*.txt'))
        print(f"Found {len(gt_files)} ground truth files.")

        for label_path in tqdm(gt_files):
            skip_computation = False
            img_id = os.path.basename(label_path)
            pred_path = os.path.join(self.pred_dir, img_id)
            
            gt_class_id,gt_boxes = self.read_class_id(label_path)
            
            if len(gt_class_id) == 0:
                #print("VUOTO")
                continue
           
            if not os.path.exists(pred_path):
                #print("COME NON DETTO")
                pred_class_id = [4,4,4,4]
                left_missed+=1
                right_missed+=1
                skip_computation = True

            else:
                pred_class_id,pred_boxes = self.read_class_id(pred_path)
                
                if not skip_computation:
                    #print("PREDICTION")

                    pred_center = self.bbox_to_center(pred_boxes)
                    #print("TRUE LABEL")
                    gt_center = self.bbox_to_center(gt_boxes)
                    

                    for i in range(len(pred_center)):
                        if not pred_center[i]:
                            if(i == 0):
                                left_missed+=1
                            elif (i==2):
                                right_missed+=1
                        if pred_center[i]:
                            box_pred_all.append(pred_center[i])
                            box_true_all.append(gt_center[i])
                            if(i == 0):
                                box_true_left.append(gt_center[i])
                                box_pred_left.append(pred_center[i])
                            elif (i ==2):
                                box_true_right.append(gt_center[i])
                                box_pred_right.append(pred_center[i])

                    # print("\n BOX PRED ALL",box_pred_all)
                    # print("\n BOX TRUE ALL",box_true_all)
                    
                    # print("\n BOX PRED LEFT",box_pred_left)
                    # print("\n BOX TRUE LEFT",box_true_left)
                    # print("\n BOX PRED RIGHT",box_pred_right)
                    # print("\n BOX TRUE RIGHT",box_true_right)


                    #time.sleep(2)

                    
                    
                    

                

        
            y_pred_all.extend(pred_class_id)
            y_true_all.extend( gt_class_id) 


            
            
        if y_true_all and y_pred_all:
            cm = confusion_matrix(y_true_all, y_pred_all)#,normalize="pred")
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.class_names)
            disp.plot(xticks_rotation=45, cmap='Blues')
            plt.title("Confusion Matrix")
            plt.tight_layout()
            plt.show()
            print(classification_report(y_true_all,y_pred_all))
            print("ALL",mean_squared_error(box_true_all, box_pred_all,multioutput="raw_values"))
            print("\n LEFT",mean_squared_error(box_true_left, box_pred_left,multioutput="raw_values"))
            print("\n RIGHT",mean_squared_error(box_true_right, box_pred_right,multioutput="raw_values"))
            print("Left misses",left_missed,"Right misses",right_missed,"Total Miss",left_missed+right_missed)


        else:
            print("Not enough data for confusion matrix.")
