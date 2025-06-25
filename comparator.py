import os
import glob
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou, ap_per_class
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import time
from tqdm import tqdm

def read_yolo_labels(txt_path,pred = False):
    """Read .txt containing yolo labels

    Args:
        txt_path (str): .txt path
        pred (bool, optional): Set to True when doing prediction so to add score colum (it is set to 1). Defaults to False.

    Returns:
        ndarray: Numpy array containing all read labels in YoLo format
    """
    boxes = []
    with open(txt_path, 'r') as f:
        for line in f.readlines():
            parts = list(map(float, line.strip().split()))
            if pred:
                
                parts.append(1)
                
            boxes.append(parts)

            
    return np.array(boxes)

def xywh2xyxy(x):
    """Converts bounding box in x,y,width,height format to [(x1,y1),(x2,y2)]

    Args:
        x (_type_): _description_

    Returns:
        _type_: _description_
    """
    y = x.copy()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def evaluate(gt_dir, pred_dir, class_names=None, iou_thresholds=np.linspace(0.5, 0.95, 10)):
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

    gt_files = glob.glob(os.path.join(gt_dir, '*.txt'))
    print(f"Found {len(gt_files)} ground truth files.")

    for label_path in tqdm(gt_files):
        img_id = os.path.basename(label_path)
        pred_path = os.path.join(pred_dir, img_id)

        gt_boxes = read_yolo_labels(label_path)
        if len(gt_boxes) == 0:
            continue

        if not os.path.exists(pred_path):
            print(f"Prediction missing for {img_id}, skipping.")
            continue

        pred_boxes = read_yolo_labels(pred_path,pred=True)
        if pred_boxes.shape[1] != 6:
            print(f"Invalid prediction format in {img_id}, expected 6 columns.")
            continue

        pred_cls = pred_boxes[:, 0].astype(int)
        pred_conf = pred_boxes[:, 5]
        pred_xywh = pred_boxes[:, 1:5]

        gt_cls = gt_boxes[:, 0].astype(int)
        gt_xywh = gt_boxes[:, 1:5]

        pred_xyxy = xywh2xyxy(pred_xywh)
        gt_xyxy = xywh2xyxy(gt_xywh)

        correct = np.zeros((len(pred_boxes), len(iou_thresholds)), dtype=bool)
        if len(gt_boxes):
            ious = box_iou(torch.tensor(pred_xyxy), torch.tensor(gt_xyxy)).numpy()
            for i, iou_thresh in enumerate(iou_thresholds):
                for pi, pc in enumerate(pred_cls):
                    matches = ious[pi] > iou_thresh
                    matched_gt = np.where(matches & (gt_cls == pc))[0]
                    if matched_gt.size > 0:
                        correct[pi, i] = True

        stats.append((correct, pred_conf, pred_cls, gt_cls))

        # Collect for confusion matrix (using IoU > 0.5 match only)
        ious = box_iou(torch.tensor(pred_xyxy), torch.tensor(gt_xyxy)).numpy()
        used_gt = set()
        for pi, pc in enumerate(pred_cls):
            iou = ious[pi]
            match_idx = np.argmax(iou)
            if iou[match_idx] > 0.5 and match_idx not in used_gt:
                y_true_all.append(gt_cls[match_idx])
                y_pred_all.append(pc)
                used_gt.add(match_idx)
            else:
                y_true_all.append(-1)  # FP (no GT match)
                y_pred_all.append(pc)

        for gi, gc in enumerate(gt_cls):
            if gi not in used_gt:
                y_true_all.append(gc)
                y_pred_all.append(-1)  # FN (GT not predicted)

    # Compute mAP
    stats = [np.concatenate(x, 0) for x in zip(*stats)] if stats else []
    print(stats)
    if len(stats) and stats[0].any():
        #precision, recall, ap, f1, ap_class_index = ap_per_class(*stats)
        tp, fp, precision, recall, f1, ap, _, p_curve, r_curve, f1_curve, x, prec_values = ap_per_class(*stats,plot=True)
        print(f"\nmAP@0.5: {ap[:, 0].mean():.4f}")
        print(f"mAP@0.5:0.95: {ap.mean():.4f}")
    else:
        print("No valid predictions or ground truth available for evaluation.")

    # Compute confusion matrix
    if y_true_all and y_pred_all:
        all_classes = sorted(set(y_true_all + y_pred_all) - {-1})
        labels = all_classes
        names = class_names if class_names else [str(i) for i in labels]

        cm = confusion_matrix(y_true_all, y_pred_all, labels=labels,normalize="pred")
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=names)
        disp.plot(xticks_rotation=45, cmap='Blues')
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.show()
    else:
        print("Not enough data for confusion matrix.")

if __name__ == "__main__":
    gt_dir = "/home/bruno/Desktop/mediapipe-eyetracker/annotate/labels/test"
    pred_dir = "/home/bruno/Desktop/mediapipe-eyetracker/results/labels/test"
    class_names = ["l_iris", "l_pupil", "r_iris", "r_pupil"] 
    evaluate(gt_dir, pred_dir, class_names=class_names)
