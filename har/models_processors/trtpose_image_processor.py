import numpy as np
from PIL.Image import Image
from har.model.trt_pose_model.postprocessor import Postprocessor
from har.model.trt_pose_model.preprocessor import Preprocessor
from har.model.trt_pose_model.model import TrtPose


class TrtposeImageProcessor:

    def __init__(self, weights_path: str, min_person_overall_confidence: float):
        self.min_person_overall_confidence = min_person_overall_confidence
        self.pose_model = TrtPose(weights_path)
        self.pose_preprocessor = Preprocessor()
        self.pose_postprocessor = Postprocessor()

    def extract_skeletons(self, image: np.ndarray) -> np.ndarray:
        img = self.pose_preprocessor(image)
        model_output = self.pose_model(img)
        output = self.pose_postprocessor(model_output)
        object_counts, objects, normalized_peaks, peak_confidences = output
        count = int(object_counts[0])
        num_joint = np.shape(objects)[-1]
        skeletons = np.zeros((count, num_joint, 3))
        for person in range(count):
            for joint in range(num_joint):
                person_in_peaks = objects[0, person, joint]
                skeletons[person, joint, 0] = normalized_peaks[0, joint, person_in_peaks, 1]
                skeletons[person, joint, 1] = normalized_peaks[0, joint, person_in_peaks, 0]
                if objects[0, person, joint] >= 0:
                    skeletons[person, joint, 2] = peak_confidences[0, joint, person_in_peaks]
        skeletons = self._delete_skeletons_with_small_overall_confidence(skeletons)
        return skeletons

    def _delete_skeletons_with_small_overall_confidence(self, multi_pose: np.ndarray) -> np.ndarray:
        poses_to_delete = []
        for person in range(len(multi_pose)):
            if np.sum(multi_pose[person, :, 2]) < self.min_person_overall_confidence:
                poses_to_delete.append(person)
        return np.delete(multi_pose, poses_to_delete, axis=0)


