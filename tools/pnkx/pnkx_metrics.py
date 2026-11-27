"""Class-aware center AP. Match within each frame, rank detections across the split."""
import numpy as np


class CenterDistanceAP:
    def __init__(self, classes, thresholds=(0.5, 1., 2., 4.)):
        self.classes = classes
        self.thresholds = thresholds
        self.gt_counts = dict.fromkeys(classes, 0)
        self.detections = {name: [] for name in classes}

    def update(self, ground_truth, predictions):
        for class_id, name in enumerate(self.classes):
            targets = ground_truth['centers'][ground_truth['labels'] == class_id, :2]
            mask = predictions['labels'] == class_id
            scores = predictions['scores'][mask]
            self.gt_counts[name] += len(targets)
            if not len(scores):
                continue
            centers = predictions['centers'][mask, :2]
            hits = np.zeros((len(scores), len(self.thresholds)), dtype=np.bool_)
            matched = np.zeros((len(self.thresholds), len(targets)), dtype=np.bool_)
            for index in np.argsort(-scores, kind='stable'):
                distances = np.linalg.norm(targets - centers[index], axis=1)
                if not len(distances):
                    continue
                for col, threshold in enumerate(self.thresholds):
                    available = np.where(matched[col], np.inf, distances)
                    best = np.argmin(available)
                    if available[best] <= threshold:
                        matched[col, best] = True
                        hits[index, col] = True
            self.detections[name].append((scores, hits))

    def compute(self):
        metrics = {}
        for name in self.classes:
            total = self.gt_counts[name]
            metrics[f'center_GT/{name}'] = total
            blocks = self.detections[name]
            ranked = np.empty((0, len(self.thresholds)), dtype=np.bool_)
            if blocks:
                scores = np.concatenate([block[0] for block in blocks])
                ranked = np.concatenate([block[1] for block in blocks])[np.argsort(-scores, kind='stable')]
            for col, threshold in enumerate(self.thresholds):
                tp = np.cumsum(ranked[:, col])
                recall = np.r_[0., tp / max(1, total), 1.]
                precision = np.r_[0., tp / np.arange(1, len(tp) + 1), 0.]
                envelope = np.maximum.accumulate(precision[::-1])[::-1]
                metrics[f'center_AP/{name}@{threshold}m'] = float(np.dot(np.diff(recall), envelope[1:]))
        for threshold in self.thresholds:
            aps = [metrics[f'center_AP/{name}@{threshold}m'] for name in self.classes if self.gt_counts[name]]
            metrics[f'center_mAP@{threshold}m'] = float(np.mean(aps)) if aps else 0.
        return metrics
