"""مولّد تلقائياً — مكتبة hep_ml لـ APL.

مكتبة hep_ml للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية hep_ml، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

HEP_ML_FUNCS = {
    "هيب_مل_بريبروسيسينج_بين_ترانسفورمير": "hep_ml.preprocessing.BinTransformer",
    "هيب_مل_بريبروسيسينج_بين_ترانسفورمير_ترانسفورم": "hep_ml.preprocessing.BinTransformer.transform",
    "هيب_مل_بريبروسيسينج_بين_ترانسفورمير_ضبط_ترانسفورم_ريكويست": "hep_ml.preprocessing.BinTransformer.set_transform_request",
    "هيب_مل_بريبروسيسينج_بين_ترانسفورمير_ضبط_فيت_ريكويست": "hep_ml.preprocessing.BinTransformer.set_fit_request",
    "هيب_مل_بريبروسيسينج_بين_ترانسفورمير_فيت": "hep_ml.preprocessing.BinTransformer.fit",
    "هيب_مل_بريبروسيسينج_يرون_ترانسفورمير": "hep_ml.preprocessing.IronTransformer",
    "هيب_مل_بريبروسيسينج_يرون_ترانسفورمير_ترانسفورم": "hep_ml.preprocessing.IronTransformer.transform",
    "هيب_مل_بريبروسيسينج_يرون_ترانسفورمير_ضبط_فيت_ريكويست": "hep_ml.preprocessing.IronTransformer.set_fit_request",
    "هيب_مل_بريبروسيسينج_يرون_ترانسفورمير_فيت": "hep_ml.preprocessing.IronTransformer.fit",
    "هيب_مل_تري_سكليرن_كلوستيرينج_تري": "hep_ml.tree.SklearnClusteringTree",
    "هيب_مل_تري_سكليرن_كلوستيرينج_تري_بريبار_بيانات": "hep_ml.tree.SklearnClusteringTree.prepare_data",
    "هيب_مل_تري_سكليرن_كلوستيرينج_تري_ترانسفورم": "hep_ml.tree.SklearnClusteringTree.transform",
    "هيب_مل_تري_سكليرن_كلوستيرينج_تري_جلب_ليف_قيم": "hep_ml.tree.SklearnClusteringTree.get_leaf_values",
    "هيب_مل_تري_سكليرن_كلوستيرينج_تري_ضبط_سكور_ريكويست": "hep_ml.tree.SklearnClusteringTree.set_score_request",
    "هيب_مل_تري_سكليرن_كلوستيرينج_تري_ضبط_فيت_ريكويست": "hep_ml.tree.SklearnClusteringTree.set_fit_request",
    "هيب_مل_تري_كلوستيرينج_تري": "hep_ml.tree.ClusteringTree",
    "هيب_مل_تري_كلوستيرينج_تري_بريبار_بيانات": "hep_ml.tree.ClusteringTree.prepare_data",
    "هيب_مل_تري_كلوستيرينج_تري_بريديكت": "hep_ml.tree.ClusteringTree.predict",
    "هيب_مل_تري_كلوستيرينج_تري_ترانسفورم": "hep_ml.tree.ClusteringTree.transform",
    "هيب_مل_تري_كلوستيرينج_تري_جلب_ليف_قيم": "hep_ml.tree.ClusteringTree.get_leaf_values",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_أساس": "hep_ml.gradientboosting.UGradientBoostingBase",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_أساس_ديسيسيون_فونكتيون": "hep_ml.gradientboosting.UGradientBoostingBase.decision_function",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_أساس_ستاجيد_ديسيسيون_فونكتيون": "hep_ml.gradientboosting.UGradientBoostingBase.staged_decision_function",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_أساس_ضبط_فيت_ريكويست": "hep_ml.gradientboosting.UGradientBoostingBase.set_fit_request",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_أساس_فيت": "hep_ml.gradientboosting.UGradientBoostingBase.fit",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_ريجريسور": "hep_ml.gradientboosting.UGradientBoostingRegressor",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_ريجريسور_بريديكت": "hep_ml.gradientboosting.UGradientBoostingRegressor.predict",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_ريجريسور_ستاجيد_بريديكت": "hep_ml.gradientboosting.UGradientBoostingRegressor.staged_predict",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_ريجريسور_ضبط_سكور_ريكويست": "hep_ml.gradientboosting.UGradientBoostingRegressor.set_score_request",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_ريجريسور_ضبط_فيت_ريكويست": "hep_ml.gradientboosting.UGradientBoostingRegressor.set_fit_request",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_ريجريسور_فيت": "hep_ml.gradientboosting.UGradientBoostingRegressor.fit",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير": "hep_ml.gradientboosting.UGradientBoostingClassifier",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير_بريديكت": "hep_ml.gradientboosting.UGradientBoostingClassifier.predict",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير_بريديكت_بروبا": "hep_ml.gradientboosting.UGradientBoostingClassifier.predict_proba",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير_ستاجيد_بريديكت_بروبا": "hep_ml.gradientboosting.UGradientBoostingClassifier.staged_predict_proba",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير_ضبط_سكور_ريكويست": "hep_ml.gradientboosting.UGradientBoostingClassifier.set_score_request",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير_ضبط_فيت_ريكويست": "hep_ml.gradientboosting.UGradientBoostingClassifier.set_fit_request",
    "هيب_مل_جرادينتبوستينج_U_جرادينت_بوستينج_كلاسيفير_فيت": "hep_ml.gradientboosting.UGradientBoostingClassifier.fit",
    "هيب_مل_ريويغت_GB_ريويغتير": "hep_ml.reweight.GBReweighter",
    "هيب_مل_ريويغت_GB_ريويغتير_بريديكت_ويغتس": "hep_ml.reweight.GBReweighter.predict_weights",
    "هيب_مل_ريويغت_GB_ريويغتير_ضبط_فيت_ريكويست": "hep_ml.reweight.GBReweighter.set_fit_request",
    "هيب_مل_ريويغت_GB_ريويغتير_فيت": "hep_ml.reweight.GBReweighter.fit",
    "هيب_مل_ريويغت_بينس_ريويغتير": "hep_ml.reweight.BinsReweighter",
    "هيب_مل_ريويغت_بينس_ريويغتير_بريديكت_ويغتس": "hep_ml.reweight.BinsReweighter.predict_weights",
    "هيب_مل_ريويغت_بينس_ريويغتير_ضبط_فيت_ريكويست": "hep_ml.reweight.BinsReweighter.set_fit_request",
    "هيب_مل_ريويغت_بينس_ريويغتير_فيت": "hep_ml.reweight.BinsReweighter.fit",
    "هيب_مل_ريويغت_بينس_ريويغتير_كومبوت_بين_ينديسيس": "hep_ml.reweight.BinsReweighter.compute_bin_indices",
    "هيب_مل_ريويغت_ريويغتير_ميكسين": "hep_ml.reweight.ReweighterMixin",
    "هيب_مل_ريويغت_ريويغتير_ميكسين_بريديكت_ويغتس": "hep_ml.reweight.ReweighterMixin.predict_weights",
    "هيب_مل_ريويغت_ريويغتير_ميكسين_فيت": "hep_ml.reweight.ReweighterMixin.fit",
    "هيب_مل_ريويغت_فولدينج_ريويغتير": "hep_ml.reweight.FoldingReweighter",
    "هيب_مل_ريويغت_فولدينج_ريويغتير_بريديكت_ويغتس": "hep_ml.reweight.FoldingReweighter.predict_weights",
    "هيب_مل_ريويغت_فولدينج_ريويغتير_ضبط_فيت_ريكويست": "hep_ml.reweight.FoldingReweighter.set_fit_request",
    "هيب_مل_ريويغت_فولدينج_ريويغتير_فيت": "hep_ml.reweight.FoldingReweighter.fit",
    "هيب_مل_سبلوت_كومبوت_سويغتس": "hep_ml.splot.compute_sweights",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير": "hep_ml.speedup.LookupClassifier",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_بريديكت": "hep_ml.speedup.LookupClassifier.predict",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_بريديكت_بروبا": "hep_ml.speedup.LookupClassifier.predict_proba",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_ترانسفورم": "hep_ml.speedup.LookupClassifier.transform",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_تشيك_ديمينسيونس": "hep_ml.speedup.LookupClassifier.check_dimensions",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_ضبط_سكور_ريكويست": "hep_ml.speedup.LookupClassifier.set_score_request",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_ضبط_فيت_ريكويست": "hep_ml.speedup.LookupClassifier.set_fit_request",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_فيت": "hep_ml.speedup.LookupClassifier.fit",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_كونفيرت_بينس_إلى_لوكوب_فهرس": "hep_ml.speedup.LookupClassifier.convert_bins_to_lookup_index",
    "هيب_مل_سبيدوب_لوكوب_كلاسيفير_كونفيرت_لوكوب_فهرس_إلى_بينس": "hep_ml.speedup.LookupClassifier.convert_lookup_index_to_bins",
    "هيب_مل_كومونوتيلس_إلى_بانداس_داتافرام": "hep_ml.commonutils.to_pandas_dataframe",
    "هيب_مل_كومونوتيلس_بويلد_نورماليزير": "hep_ml.commonutils.build_normalizer",
    "هيب_مل_كومونوتيلس_ترين_تيست_قسّم": "hep_ml.commonutils.train_test_split",
    "هيب_مل_كومونوتيلس_تشيك_عينة_ويغت": "hep_ml.commonutils.check_sample_weight",
    "هيب_مل_كومونوتيلس_تشيك_كسيو": "hep_ml.commonutils.check_xyw",
    "هيب_مل_كومونوتيلس_تشيك_ونيفورم_لابيل": "hep_ml.commonutils.check_uniform_label",
    "هيب_مل_كومونوتيلس_جينيرات_عينة": "hep_ml.commonutils.generate_sample",
    "هيب_مل_كومونوتيلس_خذ_آخر": "hep_ml.commonutils.take_last",
    "هيب_مل_كومونوتيلس_خذ_فيتوريس": "hep_ml.commonutils.take_features",
    "هيب_مل_كومونوتيلس_سكور_إلى_بروبا": "hep_ml.commonutils.score_to_proba",
    "هيب_مل_كومونوتيلس_سيجمويد_فونكتيون": "hep_ml.commonutils.sigmoid_function",
    "هيب_مل_كومونوتيلس_طبّق_عند_كلوستير": "hep_ml.commonutils.map_on_cluster",
    "هيب_مل_كومونوتيلس_كومبوت_كن_ينديسيس_من_سام_كلاس": "hep_ml.commonutils.compute_knn_indices_of_same_class",
    "هيب_مل_كومونوتيلس_كومبوت_كن_ينديسيس_من_سيجنال": "hep_ml.commonutils.compute_knn_indices_of_signal",
    "هيب_مل_كومونوتيلس_كومبوت_كوت_فور_يفيسينسي": "hep_ml.commonutils.compute_cut_for_efficiency",
    "هيب_مل_كومونوتيلس_ويغتيد_كوانتيل": "hep_ml.commonutils.weighted_quantile",
    "هيب_مل_كومونوتيلس_ينديسيس_من_قيم": "hep_ml.commonutils.indices_of_values",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون": "hep_ml.losses.MAELossFunction",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.MAELossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.MAELossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.MAELossFunction.set_fit_request",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون_فيت": "hep_ml.losses.MAELossFunction.fit",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون_كومبوت_وبتيمال_ستيب": "hep_ml.losses.MAELossFunction.compute_optimal_step",
    "هيب_مل_لوسيس_MAE_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.MAELossFunction.negative_gradient",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون": "hep_ml.losses.MSELossFunction",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.MSELossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.MSELossFunction.set_fit_request",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون_فيت": "hep_ml.losses.MSELossFunction.fit",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون_كومبوت_وبتيمال_ستيب": "hep_ml.losses.MSELossFunction.compute_optimal_step",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.MSELossFunction.negative_gradient",
    "هيب_مل_لوسيس_MSE_لوس_فونكتيون_هيسيان": "hep_ml.losses.MSELossFunction.hessian",
    "هيب_مل_لوسيس_ادا_لوس_فونكتيون": "hep_ml.losses.AdaLossFunction",
    "هيب_مل_لوسيس_ادا_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.AdaLossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_ادا_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.AdaLossFunction.set_fit_request",
    "هيب_مل_لوسيس_ادا_لوس_فونكتيون_فيت": "hep_ml.losses.AdaLossFunction.fit",
    "هيب_مل_لوسيس_ادا_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.AdaLossFunction.negative_gradient",
    "هيب_مل_لوسيس_ادا_لوس_فونكتيون_هيسيان": "hep_ml.losses.AdaLossFunction.hessian",
    "هيب_مل_لوسيس_بين_فلاتنيس_لوس_فونكتيون": "hep_ml.losses.BinFlatnessLossFunction",
    "هيب_مل_لوسيس_بين_فلاتنيس_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.BinFlatnessLossFunction.set_fit_request",
    "هيب_مل_لوسيس_رانك_بوست_لوس_فونكتيون": "hep_ml.losses.RankBoostLossFunction",
    "هيب_مل_لوسيس_رانك_بوست_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.RankBoostLossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_رانك_بوست_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.RankBoostLossFunction.set_fit_request",
    "هيب_مل_لوسيس_رانك_بوست_لوس_فونكتيون_فيت": "hep_ml.losses.RankBoostLossFunction.fit",
    "هيب_مل_لوسيس_رانك_بوست_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.RankBoostLossFunction.negative_gradient",
    "هيب_مل_لوسيس_رانك_بوست_لوس_فونكتيون_هيسيان": "hep_ml.losses.RankBoostLossFunction.hessian",
    "هيب_مل_لوسيس_ريويغت_لوس_فونكتيون": "hep_ml.losses.ReweightLossFunction",
    "هيب_مل_لوسيس_ريويغت_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.ReweightLossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_ريويغت_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.ReweightLossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_ريويغت_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.ReweightLossFunction.set_fit_request",
    "هيب_مل_لوسيس_ريويغت_لوس_فونكتيون_فيت": "hep_ml.losses.ReweightLossFunction.fit",
    "هيب_مل_لوسيس_ريويغت_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.ReweightLossFunction.negative_gradient",
    "هيب_مل_لوسيس_سجل_لوس_فونكتيون": "hep_ml.losses.LogLossFunction",
    "هيب_مل_لوسيس_سجل_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.LogLossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_سجل_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.LogLossFunction.set_fit_request",
    "هيب_مل_لوسيس_سجل_لوس_فونكتيون_فيت": "hep_ml.losses.LogLossFunction.fit",
    "هيب_مل_لوسيس_سجل_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.LogLossFunction.negative_gradient",
    "هيب_مل_لوسيس_سجل_لوس_فونكتيون_هيسيان": "hep_ml.losses.LogLossFunction.hessian",
    "هيب_مل_لوسيس_كن_ادا_لوس_فونكتيون": "hep_ml.losses.KnnAdaLossFunction",
    "هيب_مل_لوسيس_كن_ادا_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.KnnAdaLossFunction.set_fit_request",
    "هيب_مل_لوسيس_كن_ادا_لوس_فونكتيون_كومبوت_باراميتيرس": "hep_ml.losses.KnnAdaLossFunction.compute_parameters",
    "هيب_مل_لوسيس_كن_فلاتنيس_لوس_فونكتيون": "hep_ml.losses.KnnFlatnessLossFunction",
    "هيب_مل_لوسيس_كن_فلاتنيس_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.KnnFlatnessLossFunction.set_fit_request",
    "هيب_مل_لوسيس_كومبوسيت_لوس_فونكتيون": "hep_ml.losses.CompositeLossFunction",
    "هيب_مل_لوسيس_كومبوسيت_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.CompositeLossFunction.set_fit_request",
    "هيب_مل_لوسيس_كومبوسيت_لوس_فونكتيون_فيت": "hep_ml.losses.CompositeLossFunction.fit",
    "هيب_مل_لوسيس_كومبوسيت_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.CompositeLossFunction.negative_gradient",
    "هيب_مل_لوسيس_كومبوسيت_لوس_فونكتيون_هيسيان": "hep_ml.losses.CompositeLossFunction.hessian",
    "هيب_مل_لوسيس_مجرد_فلاتنيس_لوس_فونكتيون": "hep_ml.losses.AbstractFlatnessLossFunction",
    "هيب_مل_لوسيس_مجرد_فلاتنيس_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.AbstractFlatnessLossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_مجرد_فلاتنيس_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.AbstractFlatnessLossFunction.set_fit_request",
    "هيب_مل_لوسيس_مجرد_فلاتنيس_لوس_فونكتيون_فيت": "hep_ml.losses.AbstractFlatnessLossFunction.fit",
    "هيب_مل_لوسيس_مجرد_فلاتنيس_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.AbstractFlatnessLossFunction.negative_gradient",
    "هيب_مل_لوسيس_مجرد_لوس_فونكتيون": "hep_ml.losses.AbstractLossFunction",
    "هيب_مل_لوسيس_مجرد_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.AbstractLossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_مجرد_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.AbstractLossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_مجرد_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.AbstractLossFunction.set_fit_request",
    "هيب_مل_لوسيس_مجرد_لوس_فونكتيون_فيت": "hep_ml.losses.AbstractLossFunction.fit",
    "هيب_مل_لوسيس_مجرد_لوس_فونكتيون_كومبوت_وبتيمال_ستيب": "hep_ml.losses.AbstractLossFunction.compute_optimal_step",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون": "hep_ml.losses.AbstractMatrixLossFunction",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.AbstractMatrixLossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.AbstractMatrixLossFunction.set_fit_request",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون_فيت": "hep_ml.losses.AbstractMatrixLossFunction.fit",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون_كومبوت_باراميتيرس": "hep_ml.losses.AbstractMatrixLossFunction.compute_parameters",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون_نيجاتيف_جرادينت": "hep_ml.losses.AbstractMatrixLossFunction.negative_gradient",
    "هيب_مل_لوسيس_مجرد_ماتريكس_لوس_فونكتيون_هيسيان": "hep_ml.losses.AbstractMatrixLossFunction.hessian",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون": "hep_ml.losses.HessianLossFunction",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون_بريبار_تري_بارامس": "hep_ml.losses.HessianLossFunction.prepare_tree_params",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون_بريبار_جديد_ليفيس_قيم": "hep_ml.losses.HessianLossFunction.prepare_new_leaves_values",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون_ضبط_فيت_ريكويست": "hep_ml.losses.HessianLossFunction.set_fit_request",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون_فيت": "hep_ml.losses.HessianLossFunction.fit",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون_كومبوت_وبتيمال_ستيب": "hep_ml.losses.HessianLossFunction.compute_optimal_step",
    "هيب_مل_لوسيس_هيسيان_لوس_فونكتيون_هيسيان": "hep_ml.losses.HessianLossFunction.hessian",
    "هيب_مل_ميتريكس_بين_باسيد_SDE": "hep_ml.metrics.BinBasedSDE",
    "هيب_مل_ميتريكس_بين_باسيد_SDE_ضبط_فيت_ريكويست": "hep_ml.metrics.BinBasedSDE.set_fit_request",
    "هيب_مل_ميتريكس_بين_باسيد_ثيل": "hep_ml.metrics.BinBasedTheil",
    "هيب_مل_ميتريكس_بين_باسيد_ثيل_ضبط_فيت_ريكويست": "hep_ml.metrics.BinBasedTheil.set_fit_request",
    "هيب_مل_ميتريكس_بين_باسيد_كف_M": "hep_ml.metrics.BinBasedCvM",
    "هيب_مل_ميتريكس_بين_باسيد_كف_M_ضبط_فيت_ريكويست": "hep_ml.metrics.BinBasedCvM.set_fit_request",
    "هيب_مل_ميتريكس_كن_باسيد_SDE": "hep_ml.metrics.KnnBasedSDE",
    "هيب_مل_ميتريكس_كن_باسيد_SDE_ضبط_فيت_ريكويست": "hep_ml.metrics.KnnBasedSDE.set_fit_request",
    "هيب_مل_ميتريكس_كن_باسيد_ثيل": "hep_ml.metrics.KnnBasedTheil",
    "هيب_مل_ميتريكس_كن_باسيد_ثيل_ضبط_فيت_ريكويست": "hep_ml.metrics.KnnBasedTheil.set_fit_request",
    "هيب_مل_ميتريكس_كن_باسيد_كف_M": "hep_ml.metrics.KnnBasedCvM",
    "هيب_مل_ميتريكس_كن_باسيد_كف_M_ضبط_فيت_ريكويست": "hep_ml.metrics.KnnBasedCvM.set_fit_request",
    "هيب_مل_ميتريكس_مجرد_بين_متري": "hep_ml.metrics.AbstractBinMetric",
    "هيب_مل_ميتريكس_مجرد_بين_متري_ضبط_فيت_ريكويست": "hep_ml.metrics.AbstractBinMetric.set_fit_request",
    "هيب_مل_ميتريكس_مجرد_بين_متري_فيت": "hep_ml.metrics.AbstractBinMetric.fit",
    "هيب_مل_ميتريكس_مجرد_كن_متري": "hep_ml.metrics.AbstractKnnMetric",
    "هيب_مل_ميتريكس_مجرد_كن_متري_ضبط_فيت_ريكويست": "hep_ml.metrics.AbstractKnnMetric.set_fit_request",
    "هيب_مل_ميتريكس_مجرد_كن_متري_فيت": "hep_ml.metrics.AbstractKnnMetric.fit",
    "هيب_مل_ميتريكس_مجرد_متري": "hep_ml.metrics.AbstractMetric",
    "هيب_مل_ميتريكس_مجرد_متري_ضبط_فيت_ريكويست": "hep_ml.metrics.AbstractMetric.set_fit_request",
    "هيب_مل_ميتريكس_مجرد_متري_فيت": "hep_ml.metrics.AbstractMetric.fit",
    "هيب_مل_ميتريكس_وتيلس_بريبار_ديستريبوتيون": "hep_ml.metrics_utils.prepare_distribution",
    "هيب_مل_ميتريكس_وتيلس_بين_إلى_جمّع_ينديسيس": "hep_ml.metrics_utils.bin_to_group_indices",
    "هيب_مل_ميتريكس_وتيلس_ثيل": "hep_ml.metrics_utils.theil",
    "هيب_مل_ميتريكس_وتيلس_جمّع_ينديسيس_إلى_جراوبس_ماتريكس": "hep_ml.metrics_utils.group_indices_to_groups_matrix",
    "هيب_مل_ميتريكس_وتيلس_كس_2_سامب_ويغتيد": "hep_ml.metrics_utils.ks_2samp_weighted",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_بين_ويغتس": "hep_ml.metrics_utils.compute_bin_weights",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_بين_يفيسينسيس": "hep_ml.metrics_utils.compute_bin_efficiencies",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_بين_ينديسيس": "hep_ml.metrics_utils.compute_bin_indices",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_جمّع_ويغتس": "hep_ml.metrics_utils.compute_group_weights",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_جمّع_يفيسينسيس": "hep_ml.metrics_utils.compute_group_efficiencies",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_جمّع_يفيسينسيس_حسب_ينديسيس": "hep_ml.metrics_utils.compute_group_efficiencies_by_indices",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_ديفيديد_ويغت": "hep_ml.metrics_utils.compute_divided_weight",
    "هيب_مل_ميتريكس_وتيلس_كومبوت_كدف": "hep_ml.metrics_utils.compute_cdf",
    "هيب_مل_ميتريكس_وتيلس_ويغتيد_ديفياتيون": "hep_ml.metrics_utils.weighted_deviation",
    "هيب_مل_وبوست_و_بوست_BDT": "hep_ml.uboost.uBoostBDT",
    "هيب_مل_وبوست_و_بوست_BDT_بريديكت": "hep_ml.uboost.uBoostBDT.predict",
    "هيب_مل_وبوست_و_بوست_BDT_بريديكت_بروبا": "hep_ml.uboost.uBoostBDT.predict_proba",
    "هيب_مل_وبوست_و_بوست_BDT_ديسيسيون_فونكتيون": "hep_ml.uboost.uBoostBDT.decision_function",
    "هيب_مل_وبوست_و_بوست_BDT_ستاجيد_بريديكت_بروبا": "hep_ml.uboost.uBoostBDT.staged_predict_proba",
    "هيب_مل_وبوست_و_بوست_BDT_ستاجيد_ديسيسيون_فونكتيون": "hep_ml.uboost.uBoostBDT.staged_decision_function",
    "هيب_مل_وبوست_و_بوست_BDT_ضبط_سكور_ريكويست": "hep_ml.uboost.uBoostBDT.set_score_request",
    "هيب_مل_وبوست_و_بوست_BDT_ضبط_فيت_ريكويست": "hep_ml.uboost.uBoostBDT.set_fit_request",
    "هيب_مل_وبوست_و_بوست_BDT_فيت": "hep_ml.uboost.uBoostBDT.fit",
    "هيب_مل_وبوست_و_بوست_كلاسيفير": "hep_ml.uboost.uBoostClassifier",
    "هيب_مل_وبوست_و_بوست_كلاسيفير_بريديكت": "hep_ml.uboost.uBoostClassifier.predict",
    "هيب_مل_وبوست_و_بوست_كلاسيفير_بريديكت_بروبا": "hep_ml.uboost.uBoostClassifier.predict_proba",
    "هيب_مل_وبوست_و_بوست_كلاسيفير_ستاجيد_بريديكت_بروبا": "hep_ml.uboost.uBoostClassifier.staged_predict_proba",
    "هيب_مل_وبوست_و_بوست_كلاسيفير_ضبط_سكور_ريكويست": "hep_ml.uboost.uBoostClassifier.set_score_request",
    "هيب_مل_وبوست_و_بوست_كلاسيفير_ضبط_فيت_ريكويست": "hep_ml.uboost.uBoostClassifier.set_fit_request",
    "هيب_مل_وبوست_و_بوست_كلاسيفير_فيت": "hep_ml.uboost.uBoostClassifier.fit",
}

HEP_ML_CONSTS = {
}

IMPORT_MODULES = ['hep_ml', 'hep_ml.commonutils', 'hep_ml.gradientboosting', 'hep_ml.losses', 'hep_ml.metrics', 'hep_ml.metrics_utils', 'hep_ml.preprocessing', 'hep_ml.reweight', 'hep_ml.speedup', 'hep_ml.splot', 'hep_ml.tree', 'hep_ml.uboost']
IMPORT_CHECK = r"(?<![\w.])(?:hep_ml)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

HEP_ML_HELP = [
    "# hep_ml - مكتبة hep_ml للغة APL",
]

_HEP_ML_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _hep_ml_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in HEP_ML_CONSTS:
        return HEP_ML_CONSTS[word]
    if word in HEP_ML_FUNCS:
        return HEP_ML_FUNCS[word] + (open_paren or "")
    return match.group(0)


def HEP_ML_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _HEP_ML_TOKEN.sub(_hep_ml_replace, text)
