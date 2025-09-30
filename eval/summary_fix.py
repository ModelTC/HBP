import sys 
import os 
import json 
import numpy as  np
import pandas as pd 
from tabulate import tabulate

results_dir = sys.argv[1]

def cal_mean_accuracy(data_sets, data_name, data_num, prefix, key_name):
    """
    Args:
        data_sets (list):
        data_name (str):
        data_num (int): 
        prefix (str): default "" 
        key_name (str): 
    """
    print(f"<{data_name}> length: {len(data_sets)}")
    assert len(data_sets) == data_num
    accuracy_list = [] 
    for c_set in data_sets:
        c_set = c_set.replace(" ", "_")
        filename = os.path.join(results_dir, f"{prefix}{c_set}.json")
        assert os.path.exists(filename) 
        s = json.load(open(filename))
        if key_name != "":
            accuracy_list.append(s[key_name])
        else:
            if "accuracy" in s:
                accuracy_list.append(s["accuracy"])
            else:
                accuracy_list.append(s["acc_1"])

    accuracy = np.mean(accuracy_list)
    print(f"<{data_name}> {key_name}: {accuracy}")
    return accuracy


mmlu_all_sets = [
    'college_biology',
    'college_chemistry',
    'college_computer_science',
    'college_mathematics',
    'college_physics',
    'electrical_engineering',
    'astronomy',
    'anatomy',
    'abstract_algebra',
    'machine_learning',
    'clinical_knowledge',
    'global_facts',
    'management',
    'nutrition',
    'marketing',
    'professional_accounting',
    'high_school_geography',
    'international_law',
    'moral_scenarios',
    'computer_security',
    'high_school_microeconomics',
    'professional_law',
    'medical_genetics',
    'professional_psychology',
    'jurisprudence',
    'world_religions',
    'philosophy',
    'virology',
    'high_school_chemistry',
    'public_relations',
    'high_school_macroeconomics',
    'human_sexuality',
    'elementary_mathematics',
    'high_school_physics',
    'high_school_computer_science',
    'high_school_european_history',
    'business_ethics',
    'moral_disputes',
    'high_school_statistics',
    'miscellaneous',
    'formal_logic',
    'high_school_government_and_politics',
    'prehistory',
    'security_studies',
    'high_school_biology',
    'logical_fallacies',
    'high_school_world_history',
    'professional_medicine',
    'high_school_mathematics',
    'college_medicine',
    'high_school_us_history',
    'sociology',
    'econometrics',
    'high_school_psychology',
    'human_aging',
    'us_foreign_policy',
    'conceptual_physics',
]

mmlu_accuracy = cal_mean_accuracy(
    data_sets=mmlu_all_sets,
    data_name="mmlu",
    data_num=57,
    prefix="lukaemon_mmlu_",
    key_name="accuracy"
)

# ------------------------------------------
mmlu_pro_all_sets = [
    'math',
    'physics',
    'chemistry',
    'law',
    'engineering',
    'other',
    'economics',
    'health',
    'psychology',
    'business',
    'biology',
    'philosophy',
    'computer science',
    'history',
]

mmlu_pro_accuracy = cal_mean_accuracy(
    data_sets=mmlu_pro_all_sets,
    data_name="mmlu_pro",
    data_num=14,
    prefix="mmlu_pro_",
    key_name="accuracy"
)

# --------------------------------------------------
cmmlu_subject_mapping = {
    'agronomy': '农学',
    'anatomy': '解剖学',
    'ancient_chinese': '古汉语',
    'arts': '艺术学',
    'astronomy': '天文学',
    'business_ethics': '商业伦理',
    'chinese_civil_service_exam': '中国公务员考试',
    'chinese_driving_rule': '中国驾驶规则',
    'chinese_food_culture': '中国饮食文化',
    'chinese_foreign_policy': '中国外交政策',
    'chinese_history': '中国历史',
    'chinese_literature': '中国文学',
    'chinese_teacher_qualification': '中国教师资格',
    'clinical_knowledge': '临床知识',
    'college_actuarial_science': '大学精算学',
    'college_education': '大学教育学',
    'college_engineering_hydrology': '大学工程水文学',
    'college_law': '大学法律',
    'college_mathematics': '大学数学',
    'college_medical_statistics': '大学医学统计',
    'college_medicine': '大学医学',
    'computer_science': '计算机科学',
    'computer_security': '计算机安全',
    'conceptual_physics': '概念物理学',
    'construction_project_management': '建设工程管理',
    'economics': '经济学',
    'education': '教育学',
    'electrical_engineering': '电气工程',
    'elementary_chinese': '小学语文',
    'elementary_commonsense': '小学常识',
    'elementary_information_and_technology': '小学信息技术',
    'elementary_mathematics': '初等数学',
    'ethnology': '民族学',
    'food_science': '食品科学',
    'genetics': '遗传学',
    'global_facts': '全球事实',
    'high_school_biology': '高中生物',
    'high_school_chemistry': '高中化学',
    'high_school_geography': '高中地理',
    'high_school_mathematics': '高中数学',
    'high_school_physics': '高中物理学',
    'high_school_politics': '高中政治',
    'human_sexuality': '人类性行为',
    'international_law': '国际法学',
    'journalism': '新闻学',
    'jurisprudence': '法理学',
    'legal_and_moral_basis': '法律与道德基础',
    'logical': '逻辑学',
    'machine_learning': '机器学习',
    'management': '管理学',
    'marketing': '市场营销',
    'marxist_theory': '马克思主义理论',
    'modern_chinese': '现代汉语',
    'nutrition': '营养学',
    'philosophy': '哲学',
    'professional_accounting': '专业会计',
    'professional_law': '专业法学',
    'professional_medicine': '专业医学',
    'professional_psychology': '专业心理学',
    'public_relations': '公共关系',
    'security_study': '安全研究',
    'sociology': '社会学',
    'sports_science': '体育学',
    'traditional_chinese_medicine': '中医中药',
    'virology': '病毒学',
    'world_history': '世界历史',
    'world_religions': '世界宗教'
}

cmmlu_accuracy = cal_mean_accuracy(
    data_sets=cmmlu_subject_mapping.keys(),
    data_name="cmmlu",
    data_num=67,
    prefix="cmmlu-",
    key_name="accuracy"
)

# ----------------------------------------------
bbh_multiple_choice_sets = [
    'temporal_sequences',
    'disambiguation_qa',
    'date_understanding',
    'tracking_shuffled_objects_three_objects',
    'penguins_in_a_table',
    'geometric_shapes',
    'snarks',
    'ruin_names',
    'tracking_shuffled_objects_seven_objects',
    'tracking_shuffled_objects_five_objects',
    'logical_deduction_three_objects',
    'hyperbaton',
    'logical_deduction_five_objects',
    'logical_deduction_seven_objects',
    'movie_recommendation',
    'salient_translation_error_detection',
    'reasoning_about_colored_objects',
]
bbh_free_form_sets = [
    'multistep_arithmetic_two',
    'navigate',
    'dyck_languages',
    'word_sorting',
    'sports_understanding',
    'boolean_expressions',
    'object_counting',
    'formal_fallacies',
    'causal_judgement',
    'web_of_lies',
]

bbh_score = cal_mean_accuracy(
    data_sets=bbh_multiple_choice_sets + bbh_free_form_sets,
    data_name="bbh-",
    data_num=27,
    prefix="bbh-",
    key_name="score"
)

# ----------------------------------------------
hellaswag_all_sets = ['hellaswag']

hellaswag_accuracy = cal_mean_accuracy(
    data_sets=hellaswag_all_sets,
    data_name="hellaswag",
    data_num=1,
    prefix="",
    key_name="accuracy"
)

# --------------------------------------------
drop_all_sets = ["drop"]

drop_accuracy = cal_mean_accuracy(
    data_sets=drop_all_sets,
    data_name="drop",
    data_num=1,
    prefix="",
    key_name="accuracy"
)

# -------------------------------------------
math_all_sets = ["math"]

math_accuracy = cal_mean_accuracy(
    data_sets=math_all_sets,
    data_name="math",
    data_num=1,
    prefix="",
    key_name="accuracy"
)

# -------------------------------------------------
gsm8k_all_sets = ["gsm8k"]

gsm8k_accyracy = cal_mean_accuracy(
    data_sets=gsm8k_all_sets,
    data_name="gsm8k",
    data_num=1,
    prefix="",
    key_name="accuracy"
)

# -------------------------------------------------
mathbench_sets = {
    # Practice Part
    'college': ['single_choice_cn', 'single_choice_en'],
    'high': ['single_choice_cn', 'single_choice_en'],
    'middle': ['single_choice_cn', 'single_choice_en'],
    'primary': ['cloze_cn', 'cloze_en'],
    'arithmetic': ['cloze_en'],
    # Theory part
    'college_knowledge': ['single_choice_cn', 'single_choice_en'],
    'high_knowledge': ['single_choice_cn', 'single_choice_en'],
    'middle_knowledge': ['single_choice_cn', 'single_choice_en'],
    'primary_knowledge': ['single_choice_cn', 'single_choice_en'],
}
mathbench_a_sets = [] 
mathbench_t_sets = [] 

for subset in mathbench_sets.keys():
    for name in mathbench_sets[subset]:
        merge_name = subset + "-" + name
        if "knowledge" in merge_name:
            mathbench_t_sets.append(merge_name)
        else:
            mathbench_a_sets.append(merge_name)

mathbench_a_accuracy = cal_mean_accuracy(
    data_sets=mathbench_a_sets,
    data_name="mathbench-a",
    data_num=9,
    prefix="mathbench-",
    key_name=""
)

mathbench_t_accuracy = cal_mean_accuracy(
    data_sets=mathbench_t_sets,
    data_name="mathbench-t",
    data_num=8,
    prefix="mathbench-",
    key_name=""
)

# ----------------------------------------
gpqa_all_sets = ["GPQA_diamond"]

gpqa_accuracy = cal_mean_accuracy(
    data_sets=gpqa_all_sets,
    data_name="GPQA_diamond",
    data_num=1,
    prefix="",
    key_name="accuracy"
)

# -------------------------------------------
humaneval_all_sets = ["openai_humaneval"]

humaneval_accuracy = cal_mean_accuracy(
    data_sets=humaneval_all_sets,
    data_name="openai_humaneval",
    data_num=1,
    prefix="",
    key_name="humaneval_pass@1"
)

# ------------------------------------------------
mbpp_all_sets = ["sanitized_mbpp"]

mbpp_score = cal_mean_accuracy(
    data_sets=mbpp_all_sets,
    data_name="sanitized_mbpp",
    data_num=1,
    prefix="",
    key_name="score"
)

# ------------------------------------------------
ifeval_all_sets = ["IFEval"]

ifeval_accuracy = cal_mean_accuracy(
    data_sets=ifeval_all_sets,
    data_name="IFEval",
    data_num=1,
    prefix="",
    key_name="Prompt-level-strict-accuracy"
)

######################################################
core_sets_accuracy = [
    mmlu_accuracy, mmlu_pro_accuracy, cmmlu_accuracy, bbh_score,
    math_accuracy, humaneval_accuracy, gpqa_accuracy, ifeval_accuracy,
    drop_accuracy, mbpp_score, gsm8k_accyracy, hellaswag_accuracy,
    mathbench_a_accuracy, mathbench_t_accuracy
]
core_sets_name = [
    "mmlu", "mmlu_pro", "cmmlu", "bbh",
    "math", "openai_humaneval", "GPQA_diamond", "IFEval",
    "drop", "sanitized_mbpp", "gsm8k", "hellaswag",
    "mathbench-a (average)", "mathbench-t (average)"
]

core_average = np.mean(core_sets_accuracy)


data = {
    "dataset": ["core_average"] + core_sets_name,
    "Accuracy": [core_average] + core_sets_accuracy
}
df = pd.DataFrame(data) 
print(tabulate(df, headers='keys', showindex=False))
