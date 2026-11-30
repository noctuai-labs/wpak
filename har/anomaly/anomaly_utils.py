import os


def create_videos_dirs_paths_lists(dataset_dir_path):
    anomaly_dirs_paths_set = set()
    videos_dir_paths_list = []
    masks_dir_paths_list = []
    for root, dirs, files in os.walk(dataset_dir_path):
        if 'videos' in dirs and root not in anomaly_dirs_paths_set:
            anomaly_dirs_paths_set.add(root)
    for anomaly_dir_path in anomaly_dirs_paths_set:
        videos_dir_paths_list.append(os.path.join(anomaly_dir_path, 'videos'))
    return videos_dir_paths_list
