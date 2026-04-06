from SRA_RKFC import RobustKernelCluster
import numpy as np
from sklearn.model_selection import ParameterGrid
import pandas as pd
import os

def auto_get_n_clusters(y_true):
    if y_true is None or len(y_true) == 0:
        raise ValueError("无真实标签，无法自动计算聚类数！")

    unique_labels = np.unique([str(label) for label in y_true])
    n_clusters = len(unique_labels)
    print(f"自动识别真实标签类别数: {n_clusters} (类别: {unique_labels})")
    return n_clusters

def grid_search_cluster(X, y_true, q_rate, save_path, q_true):
    n_clusters = auto_get_n_clusters(y_true)
    param_grid = {
        'kernel':['rbf'],
        'd': [2,3,4],
        'lam': [1e-5, 5 * 1e-5, 1e-4, 5 * 1e-4, 1e-3, 5 * 1e-3, 1e-2, 1e-1],
        'rho': [1e-6, 1e-5, 5 * 1e-5, 1e-4, 5 * 1e-4, 1e-3, 5 * 1e-3, 1e-2],
        'max_iter': [50]
    }

    results_list = []
    best_acc = 0.0
    best_params = None
    best_model = None


    grid = ParameterGrid(param_grid)
    print(
        f"\n开始网格搜索（聚类数：{n_clusters} | 分级：{'低' if n_clusters <= 5 else '中' if 6 <= n_clusters <= 20 else '高'} | 共{len(grid)}组参数）...")
    print("-" * 130)
    print(f"{'参数组合':<65} {'ACC':<10} {'ARI':<10} {'噪声识别比例':<15} {'最终损失':<15} {'状态':<10}")
    print("-" * 130)

    for idx, params in enumerate(grid):

        model = RobustKernelCluster(
            n_clusters=n_clusters,
            q_ratio=q_rate, **params
        )
        model.fit(X, y_true, q_true)

        final_loss = model.loss_history[-1] if model.loss_history else np.nan
        acc = model.acc_history[-1] if model.acc_history else 0.0
        ari = model.ari_history[-1] if model.ari_history else 0.0
        status = "成功"

        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_model = model
        elif acc == best_acc:
            best_params = params
            best_model = model

        result_dict = {
            "参数组合序号": idx + 1,
            "核函数类型": params.get('kernel', ''),
            "聚类数": n_clusters,
            "聚类数分级": '低' if n_clusters <= 5 else '中' if 6 <= n_clusters <= 20 else '高',
            "投影维度d": params.get('d', ''),
            "熵正则lam": params.get('lam', ''),
            "重构权重rho": params.get('rho', ''),
            "最大迭代次数max_iter": params.get('max_iter', ''),
            "准确率ACC": round(acc, 4),
            "ARI指数": round(ari, 4),
            "最终损失值": round(final_loss, 6) if not np.isnan(final_loss) else np.nan,
            "训练状态": status,
            "是否最优": "是" if (acc == best_acc and status == "成功") else "否"
        }
        results_list.append(result_dict)

        param_str = f"[{idx + 1}] {params}"
        print(f"{param_str:<65} {acc:<10.4f} {ari:<10.4f}{final_loss:<15.6f} {status:<10}")

    results_df = pd.DataFrame(results_list)

    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f"grid_search_result_{n_clusters}clusters_{timestamp}.xlsx"

    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name="参数搜索结果", index=False)

        if best_params is not None:
            best_df = pd.DataFrame({
                "参数名": ["核函数类型", "聚类数", "聚类数分级", "投影维度d", "熵正则lam", "重构权重rho",
                        "最大迭代次数max_iter",
                           "最优ACC", "最优ARI"],
                "最优值": [best_params['kernel'], n_clusters,
                           '低' if n_clusters <= 5 else '中' if 6 <= n_clusters <= 20 else '高',
                           best_params['d'], best_params['lam'], best_params['rho'],
                           best_params['max_iter'], round(best_acc, 4),
                           round(best_model.ari_history[-1], 4) if best_model else np.nan]
            })
            best_df.to_excel(writer, sheet_name="最优参数", index=False)

    print("-" * 130)
    print(f"\n网格搜索完成,结果已保存至：{save_path}")
    print(f"最优参数组合: {best_params}")
    print(f"最优准确率: {best_acc:.4f}")
    return best_model, best_params, best_acc


if __name__ == "__main__":
    data_dir = "D:\\paper\\the_exper\\experiment\\datasets\\added_noise_data"#数据目录文件
    skip_keywords = ["_original",'orlraws','MSRA25','warpAR10P','binalpha','Wine','pixraw','Yale']#筛选不进行训练的数据集
    mat_files = [
        os.path.join(data_dir, filename)
        for filename in os.listdir(data_dir)
        if filename.endswith(".mat") and not any(kw in filename for kw in skip_keywords)
    ]
    if not mat_files:
        print(f"在目录 {data_dir} 中未找到符合条件的.mat文件！")
    else:
        print(f"共找到 {len(mat_files)} 个待处理的.mat文件：")
        for idx, file in enumerate(mat_files, 1):
            print(f"   [{idx}] {os.path.basename(file)}")
        print("-" * 80)

    for file_idx, file_path in enumerate(mat_files, 1):

        print(f"\n===== 开始处理第 {file_idx}/{len(mat_files)} 个文件 =====")
        print(f"文件路径：{file_path}")

        X, y_true, feature_names, q_rate, saved_name, p_true = load_data(file_path)
        print(f"数据加载完成: 样本数={X.shape[0]}, 特征数={X.shape[1]}")

        best_model, best_params, best_acc = grid_search_cluster(
            X, y_true, q_rate,
            saved_name, p_true
        )

        if best_model is not None:
            print("\n===== 最优模型详细结果 =====")
            print(f"聚类标签: {best_model.labels_}")
            print(f"样本权重p_i: {best_model.p.astype(int)}")
            print(f"正常样本数: {int(best_model.p.sum())}")

        print(f"===== 第 {file_idx}/{len(mat_files)} 个文件处理完成 =====\n")
        print("-" * 80)
    print("\n所有.mat文件处理完成！")
