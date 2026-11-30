import cv2


class BoxesFromPoses(object):

    def __init__(self):
        pass

    def __call__(self, image, object_counts, objects, normalized_peaks, visualize=False):
        MIN_NUM_FOR_OBJECT_TO_CREATE_BOX = 3

        height = image.shape[0]
        width = image.shape[1]

        count = int(object_counts[0])
        boxes = []
        for i in range(count):
            box = [1, 1, 0, 0]
            color = (0, 0, 255)
            obj = objects[0][i]
            C = obj.shape[0]
            count_obj_self_points = 0
            for j in range(C):
                k = int(obj[j])
                if k >= 0:
                    count_obj_self_points += 1
                    peak = normalized_peaks[0][j][k]
                    if peak[0] < box[0]:
                        box[0] = peak[0]
                    if peak[0] > box[2]:
                        box[2] = peak[0]
                    if peak[1] < box[1]:
                        box[1] = peak[1]
                    if peak[1] > box[3]:
                        box[3] = peak[1]
            box[0] = round(float(box[0]) * height)
            box[2] = round(float(box[2]) * height)
            box[1] = round(float(box[1]) * width)
            box[3] = round(float(box[3]) * width)
            if count_obj_self_points >= MIN_NUM_FOR_OBJECT_TO_CREATE_BOX:
                boxes.append(box)
                if visualize:
                    image = cv2.rectangle(image, (box[1], box[0]), (box[3], box[2]), color, 3)
        return boxes
