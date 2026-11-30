import torch
import trt_pose.plugins


class ParseObjects(object):
    def __init__(
        self,
        topology,
        cmap_threshold=0.1,
        link_threshold=0.1,
        cmap_window=5,
        line_integral_samples=7,
        max_num_parts=100,
        max_num_objects=100,
    ):
        self.topology = topology
        self.cmap_threshold = cmap_threshold
        self.link_threshold = link_threshold
        self.cmap_window = cmap_window
        self.line_integral_samples = line_integral_samples
        self.max_num_parts = max_num_parts
        self.max_num_objects = max_num_objects

    def __call__(self, cmap, paf):
        # print(cmap.shape, paf.shape)
        peak_counts, peaks, peak_confidences = trt_pose.plugins.find_peaks(
            cmap, self.cmap_threshold, self.cmap_window, self.max_num_parts
        )

        peak_confidences = peak_confidences.numpy().copy()
        normalized_peaks = trt_pose.plugins.refine_peaks(
            peak_counts, peaks, cmap, self.cmap_window
        )
        score_graph = trt_pose.plugins.paf_score_graph(
            paf,
            self.topology,
            peak_counts,
            normalized_peaks,
            self.line_integral_samples,
        )

        # obliczenie kosztu polaczen
        connections = trt_pose.plugins.assignment(
            score_graph, self.topology, peak_counts, self.link_threshold
        )
        # w objects mamy nr czlowieczka do ktorego nalezy czesc ciala [0,1,2] dla dwoch ludziow -1 nieprzyporzadkowane
        object_counts, objects = trt_pose.plugins.connect_parts(
            connections, self.topology, peak_counts, self.max_num_objects
        )

        return object_counts, objects, normalized_peaks, peak_confidences
