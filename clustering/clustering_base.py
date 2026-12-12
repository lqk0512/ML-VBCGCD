#!/usr/bin/env python
# -*- coding: utf-8 -*-

from abc import ABC
from abc import abstractmethod
from typing_extensions import override

import numpy as np

from sklearn.metrics import classification_report
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix

class ClusteringBase(ABC):

    def __init__(self, num_classes, label_offset = 0):
        self.num_classes = num_classes
        self.label_offset = label_offset

    @abstractmethod
    def fit(self, features):
        '''
        Fit the clustering model
        '''

    @abstractmethod
    def _pre_predict(self, features):
        '''
        Predict the cluster labels with clustering model
        '''

    def predict(self, features, labels, with_known=True):
        '''
        Predict the cluster labels and align with the ground truth labels
        '''
        pred = self._pre_predict(features)
        pred = np.asarray(pred).reshape(-1)
        label = np.asarray(labels).reshape(-1)

        novel_mask = label >= self.label_offset

        print("\n===== RAW CLUSTER DEBUG =====")
        print("label_offset:", self.label_offset)
        print("Raw cluster distribution:",
            np.unique(pred, return_counts=True))
        print("Novel GT distribution:",
            np.unique(label[novel_mask] - self.label_offset,
                        return_counts=True))
        print("Raw novel cluster distribution:",
            np.unique(pred[novel_mask], return_counts=True))
        print("============================\n")
        return self._align_clusterId_labelId(pred, labels, with_known)


    # def _align_clusterId_labelId(self, pred, label, with_known=True):

    #     self.label = label

    #     novel_mask = (label >= self.label_offset) == True
    #     print("label_offset", self.label_offset)
    #     #print("novel_mask", novel_mask)
    #     scaled_label = label - self.label_offset

    #     #print("scaled_label", scaled_label)
    #     #print("pred", np.unique(pred, return_counts=True))

    #     # Compute the confusion matrix
    #     if with_known:
    #         conf_matrix = confusion_matrix(y_true = scaled_label[novel_mask], y_pred = pred[novel_mask])
    #     else:
    #         conf_matrix = confusion_matrix(y_true = scaled_label, y_pred = pred)

    #     # Use the Hungarian algorithm to find the optimal assignment
    #     row_ind, col_ind = linear_sum_assignment(-conf_matrix)

    #     #print("row_ind", row_ind)
    #     #print("col_ind", col_ind)

    #     # Create a new array to hold the matched cluster IDs
    #     self.matched_clusters = np.zeros_like(pred)

    #     # Assign the matched cluster IDs
    #     for i, j in zip(row_ind, col_ind):
    #         self.matched_clusters[pred == j] = i

    #     self.matched_clusters += self.label_offset

    #     return self.matched_clusters

    def _align_clusterId_labelId(self, pred, label, with_known=True):
        pred = np.asarray(pred).reshape(-1)
        label = np.asarray(label).reshape(-1)

        if len(pred) != len(label):
            raise ValueError(
                f"pred and label have different lengths: "
                f"{len(pred)} vs {len(label)}"
            )

        self.label = label.copy()

        # Cluster predictions are expected to be 0, ..., num_classes - 1.
        novel_mask = label >= self.label_offset

        if with_known:
            # Preserve the original labels of known/replay samples.
            matched = label.copy()
        else:
            # When all samples participate in clustering alignment,
            # initialize the output with the offset labels.
            matched = np.full_like(label, self.label_offset)

            novel_mask = np.ones(len(label), dtype=bool)

        print("label_offset:", self.label_offset)
        print("Known samples:", int((~novel_mask).sum()) if with_known else 0)
        print("Novel samples for alignment:", int(novel_mask.sum()))

        if not np.any(novel_mask):
            self.matched_clusters = matched
            return matched

        novel_pred = pred[novel_mask]
        novel_labels = label[novel_mask] - self.label_offset

        # Keep the confusion matrix dimensions fixed to the expected
        # number of novel classes, even if a class/cluster is absent.
        class_ids = np.arange(self.num_classes)

        conf_matrix = confusion_matrix(
            y_true=novel_labels,
            y_pred=novel_pred,
            labels=class_ids
        )

        row_ind, col_ind = linear_sum_assignment(-conf_matrix)

        # Map each predicted cluster ID to its matched class ID.
        cluster_to_class = np.arange(self.num_classes)
        for class_id, cluster_id in zip(row_ind, col_ind):
            cluster_to_class[cluster_id] = class_id

        if np.any(novel_pred < 0) or np.any(novel_pred >= self.num_classes):
            raise ValueError(
                f"Cluster IDs outside [0, {self.num_classes - 1}]: "
                f"{np.unique(novel_pred)}"
            )

        matched[novel_mask] = (
            self.label_offset + cluster_to_class[novel_pred]
        )

        self.matched_clusters = matched
        return matched

    def evaluate(self):
        # Generate a classification report
        report = classification_report(self.label, self.matched_clusters)
        return report

