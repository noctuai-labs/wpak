import os
import json

RESULTS_DIRS_PATHS = {
    'modified_nms_and_pose_box_confidence_update_results_dir': '/home/michal/Documents/Research/har/research-har-pipeline/results/gwap_st_gcn_real_data_seq_len_80_beg_zeros_prob_0.8_speedup_augm_True_cover_augm_prob_0.4_mask_augm_prob_0.4_soft_l_smoothing_0.0/modified_nms_and_pose_box_confidence_update_/results',
    'modified_nms_results_dir': '/home/michal/Documents/Research/har/research-har-pipeline/results/gwap_st_gcn_real_data_seq_len_80_beg_zeros_prob_0.8_speedup_augm_True_cover_augm_prob_0.4_mask_augm_prob_0.4_soft_l_smoothing_0.0/modified_nms_/results',
    'no_modification_results_dir': '/home/michal/Documents/Research/har/research-har-pipeline/results/gwap_st_gcn_real_data_seq_len_80_beg_zeros_prob_0.8_speedup_augm_True_cover_augm_prob_0.4_mask_augm_prob_0.4_soft_l_smoothing_0.0/no_modification_/results'
}


STATISTICS_DICT_DIR = '/home/michal/Documents/Research/har/research-har-pipeline/results/gwap_st_gcn_real_data_seq_len_80_beg_zeros_prob_0.8_speedup_augm_True_cover_augm_prob_0.4_mask_augm_prob_0.4_soft_l_smoothing_0.0'


def compare_analyze_mode_statistics():
    statistics_dict = {}
    for mode_results_name, mode_results_dir_path in RESULTS_DIRS_PATHS.items():
        statistics_dict[mode_results_name] = {'no_smoothing': {'detections_number': 0, 'sum_of_objects_confidences': 0, 'sum_of_action_confidences': 0},
                                              'smoothing': {'detections_number': 0, 'sum_of_objects_confidences': 0, 'sum_of_action_confidences': 0}}
        for results_file_name in os.listdir(mode_results_dir_path):
            results_file_path = os.path.join(mode_results_dir_path, results_file_name)
            file_statistics = get_file_statistics(results_file_path)
            for statistic_name in file_statistics:
                if 'no_smoothing' in results_file_name:
                    statistics_dict[mode_results_name]['no_smoothing'][statistic_name] += file_statistics[statistic_name]
                else:
                    statistics_dict[mode_results_name]['smoothing'][statistic_name] += file_statistics[statistic_name]
        for smoothing_info in statistics_dict[mode_results_name]:
            statistics_dict[mode_results_name][smoothing_info]['average_of_objects_confidences'] =\
                statistics_dict[mode_results_name][smoothing_info]['sum_of_objects_confidences'] / statistics_dict[mode_results_name][smoothing_info]['detections_number']
            del statistics_dict[mode_results_name][smoothing_info]['sum_of_objects_confidences']
            statistics_dict[mode_results_name][smoothing_info]['average_of_action_confidences'] =\
                statistics_dict[mode_results_name][smoothing_info]['sum_of_action_confidences'] / statistics_dict[mode_results_name][smoothing_info]['detections_number']
            del statistics_dict[mode_results_name][smoothing_info]['sum_of_action_confidences']
    save_statistics_dict(statistics_dict)


def get_file_statistics(results_file_path):
    with open(results_file_path) as f:
        content = f.readlines()
    results_lines_list = [x.strip() for x in content]
    results_dict = {'detections_number': 0, 'sum_of_objects_confidences': 0, 'sum_of_action_confidences': 0}
    for results_line in results_lines_list:
        frame_num, x1, y1, x2, y2, tr_ind, act_id, obj_det_conf, action_conf, anomaly_score = results_line.split(' ')
        results_dict['detections_number'] += 1
        results_dict['sum_of_objects_confidences'] += float(obj_det_conf)
        results_dict['sum_of_action_confidences'] += float(action_conf)
    return results_dict


def save_statistics_dict(dict):
    path = os.path.join(STATISTICS_DICT_DIR, 'mode_statistics.json')
    with open(path, 'w') as fp:
        json.dump(dict, fp)


def main():
    compare_analyze_mode_statistics()


if __name__ == '__main__':
    main()
