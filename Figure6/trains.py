import os
from model import model_xgb, model_logreg, model_rf, MLP, MoE, Transformer, train, plotter, get_mask, hierarchical_train
import pickle
import json
import numpy as np

folder = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(folder,'best.json'), 'r') as f:
    best_config = json.load(f)

selected = "JMG7_2C-20221130T083402-093402.mp4"

# 0: General, 1: PVC/Cap, 2: PPBall, 3: LTube
model_dict = {
    0: "general",
    1: "pvc",
    2: "ppball",
    3: "ltube"
}

os.makedirs(os.path.join(folder,'models'), exist_ok=True)
os.makedirs(os.path.join(folder,'balanced_acc_sub'), exist_ok=True)
os.makedirs(os.path.join(folder,'cm_sub'), exist_ok=True)
os.makedirs(os.path.join(folder,'predictions_sub'), exist_ok=True)
os.makedirs(os.path.join(folder,'balanced_acc'), exist_ok=True)
os.makedirs(os.path.join(folder,'cm'), exist_ok=True)
os.makedirs(os.path.join(folder,'predictions'), exist_ok=True)

def run_hierarchical(model_factory, configs, name_prefix):
    models, _, y_probas, prob, bals, cms = hierarchical_train(
        model_factory,
        configs,
        selected=selected,
        reset=True,
        bals=True,
        video=True
    )
    mask = get_mask(selected, y_label=4)
    prob = prob[~mask]
    from matplotlib import pyplot as plt
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams.update({'font.family':'Arial'})
    cm, bal = plotter(prob, plt, selected=selected, y_label=4)
    plt.savefig(os.path.join(folder,f"cm/{name_prefix}_cm.pdf"), bbox_inches='tight')
    for i in range(4):
        with open(os.path.join(folder,f"models/{name_prefix}_{model_dict[i]}.pkl"), 'wb') as f:
            pickle.dump(models[i], f)
        with open(os.path.join(folder,f"balanced_acc_sub/{name_prefix}_{model_dict[i]}_bal.txt"), 'w') as f:
            f.write(str(bals[i]))
        np.save(os.path.join(folder,f"cm_sub/{name_prefix}_{model_dict[i]}_cm.npy"), cms[i])
        np.save(os.path.join(folder,f"predictions_sub/{name_prefix}_{model_dict[i]}_pred.npy"), y_probas[i])
    with open(os.path.join(folder,f"balanced_acc/{name_prefix}_bal.txt"), 'w') as f:
        f.write(str(bal))
    np.save(os.path.join(folder,f"cm/{name_prefix}_cm.npy"), cm)
    np.save(os.path.join(folder,f"predictions/{name_prefix}_pred.npy"), prob)
    print(f"{name_prefix} done")

def run_flat(model, name_prefix):
    y_pred, y_proba, test_y = train(model, selected=selected, y_label=4, reset=False, video=True, test_y=True)
    from matplotlib import pyplot as plt
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams.update({'font.family':'Arial'})
    cm, bal = plotter(y_pred, plt, selected=selected, y_label=4, test_y=test_y)
    plt.savefig(os.path.join(folder,f"cm/{name_prefix}_cm.pdf"), bbox_inches='tight')
    with open(os.path.join(folder,f"models/{name_prefix}.pkl"), 'wb') as f:
        pickle.dump(model, f)
    with open(os.path.join(folder,f"balanced_acc/{name_prefix}_bal.txt"), 'w') as f:
        f.write(str(bal))
    np.save(os.path.join(folder,f"cm/{name_prefix}_cm.npy"), cm)
    np.save(os.path.join(folder,f"predictions/{name_prefix}_pred.npy"), y_proba)
    print(f"{name_prefix} done")

#Hierarchical XGB
configs = []
for i in range(4):
    config_key = f"0{i}"
    config = best_config[config_key]
    configs.append(config)
run_hierarchical(lambda params: model_xgb(params), configs, "hierarchical_xgb")

#Flat XGB
run_flat(model_xgb(params=best_config["04"]), "flat_xgb")

#Hierarchical LR
configs = []
for i in range(4):
    config_key = f"1{i}"
    config = best_config[config_key]
    configs.append(config)
run_hierarchical(lambda params: model_logreg(params), configs, "hierarchical_lr")

#Flat LR
run_flat(model_logreg(params=best_config["14"]), "flat_lr")

#Hierarchical RF
configs = []
for i in range(4):
    config_key = f"2{i}"
    config = best_config[config_key]
    configs.append(config)
run_hierarchical(lambda params: model_rf(params), configs, "hierarchical_rf")

#Flat RF
run_flat(model_rf(params=best_config["24"]), "flat_rf")

#Hierarchical MLP
run_hierarchical(lambda params: MLP(), [None] * 4, "hierarchical_mlp")

#Flat MLP
run_flat(MLP(), "flat_mlp")

#Hierarchical MoE
run_hierarchical(lambda params: MoE(), [None] * 4, "hierarchical_moe")

#Flat MoE
run_flat(MoE(), "flat_moe")

#Hierarchical Transformer 512 (rotation)
run_hierarchical(lambda params: Transformer(hidden_dim=512, rotation=True), [None] * 4, "hierarchical_transformer-512-rot")

#Flat Transformer 512 (rotation)
run_flat(Transformer(hidden_dim=512, rotation=True), "flat_transformer-512-rot")

#Hierarchical Transformer 256 (rotation)
run_hierarchical(lambda params: Transformer(hidden_dim=256, rotation=True), [None] * 4, "hierarchical_transformer-256-rot")

#Flat Transformer 256 (rotation)
run_flat(Transformer(hidden_dim=256, rotation=True), "flat_transformer-256-rot")
