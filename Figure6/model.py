import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import xgboost

lucky_number = 42

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

features_max = ['snout - leftear', 'snout - rightear', 'snout - shoulder', 'snout - spine', 'snout - tailbase', 'leftear - rightear', 'leftear - shoulder', 'leftear - spine', 'leftear - tailbase', 'rightear - shoulder', 'rightear - spine', 'rightear - tailbase', 'shoulder - spine', 'shoulder - tailbase', 'spine - tailbase', 'snout - platform', 'snout - pp_ball1', 'snout - pp_ball2', 'snout - l_tube', 'snout - s_tube', 'spine - platform', 'spine - pp_ball1', 'spine - pp_ball2', 'spine - l_tube', 'spine - s_tube', 'pp_ball1_head_orientation', 'pp_ball2_head_orientation', 's_tube_head_orientation', 'l_tube_head_orientation', 'platform_head_orientation', 'center_head_orientation', 'pp_ball1_body_orientation', 'pp_ball2_body_orientation', 's_tube_body_orientation', 'l_tube_body_orientation', 'platform_body_orientation', 'center_body_orientation', 'velocity_45f', 'velocity_30f', 'velocity_15f', 'velocity_10f', 'velocity_5f', 'velocity_1f']
features = [('l2_mice', 'snout-leftear'), ('l2_mice', 'snout-rightear'), ('l2_mice', 'snout-shoulder'), ('l2_mice', 'snout-spine'), ('l2_mice', 'snout-tailbase'), ('l2_mice', 'leftear-rightear'), ('l2_mice', 'leftear-shoulder'), ('l2_mice', 'leftear-spine'), ('l2_mice', 'leftear-tailbase'), ('l2_mice', 'rightear-shoulder'), ('l2_mice', 'rightear-spine'), ('l2_mice', 'rightear-tailbase'), ('l2_mice', 'shoulder-spine'), ('l2_mice', 'shoulder-tailbase'), ('l2_mice', 'spine-tailbase'), ('l2_mice_obj', 'snout-platform'), ('l2_mice_obj', 'snout-spout'), ('l2_mice_obj', 'snout-pp_ball1'), ('l2_mice_obj', 'snout-pp_ball2'), ('l2_mice_obj', 'snout-l_tube'), ('l2_mice_obj', 'snout-s_tube'), ('l2_mice_obj', 'spine-platform'), ('l2_mice_obj', 'spine-spout'), ('l2_mice_obj', 'spine-pp_ball1'), ('l2_mice_obj', 'spine-pp_ball2'), ('l2_mice_obj', 'spine-l_tube'), ('l2_mice_obj', 'spine-s_tube'), ('tristate', 'away'), ('tristate', 'hunt'), ('tristate', 'giveup'), ('bucket', 'center_x'), ('bucket', 'center_y'), ('bucket', 'major_axis'), ('bucket', 'minor_axis'), ('bucket', 'angle_rad'), ('post_processing', 'mean_head_x'), ('post_processing', 'mean_head_y'), ('mice_orientation', 'head_platform_orientation'), ('mice_orientation', 'head_spout_orientation'), ('mice_orientation', 'head_pp_ball1_orientation'), ('mice_orientation', 'head_pp_ball2_orientation'), ('mice_orientation', 'head_l_tube_orientation'), ('mice_orientation', 'head_s_tube_orientation'), ('mice_orientation', 'body_platform_orientation'), ('mice_orientation', 'body_spout_orientation'), ('mice_orientation', 'body_pp_ball1_orientation'), ('mice_orientation', 'body_pp_ball2_orientation'), ('mice_orientation', 'body_l_tube_orientation'), ('mice_orientation', 'body_s_tube_orientation'), ('mice_orientation', 'head_center_orientation'), ('mice_orientation', 'body_center_orientation')]
feat2d = [('l2_mice', 'snout-rightear'), ('l2_mice', 'snout-shoulder'), ('l2_mice', 'snout-spine'), ('l2_mice', 'snout-tailbase'), ('l2_mice', 'leftear-rightear'), ('l2_mice', 'leftear-shoulder'), ('l2_mice', 'leftear-spine'), ('l2_mice', 'leftear-tailbase'), ('l2_mice', 'rightear-shoulder'), ('l2_mice', 'rightear-spine'), ('l2_mice', 'rightear-tailbase'), ('l2_mice', 'shoulder-spine'), ('l2_mice', 'shoulder-tailbase'), ('l2_mice', 'spine-tailbase'), ('l2_mice_obj', 'snout-platform'), ('l2_mice_obj', 'snout-spout'), ('l2_mice_obj', 'snout-pp_ball1'), ('l2_mice_obj', 'snout-pp_ball2'), ('l2_mice_obj', 'snout-l_tube'), ('l2_mice_obj', 'spine-platform'), ('l2_mice_obj', 'spine-spout'), ('l2_mice_obj', 'spine-pp_ball1'), ('l2_mice_obj', 'spine-pp_ball2'), ('l2_mice_obj', 'spine-l_tube'), ('tristate', 'away'), ('tristate', 'hunt'), ('tristate', 'giveup'), ('bucket', 'center_x'), ('bucket', 'center_y'), ('bucket', 'major_axis'), ('bucket', 'minor_axis'), ('bucket', 'angle_rad'), ('post_processing', 'mean_head_x'), ('post_processing', 'mean_head_y'), ('mice_orientation', 'head_platform_orientation'), ('mice_orientation', 'head_spout_orientation'), ('mice_orientation', 'head_pp_ball1_orientation'), ('mice_orientation', 'head_pp_ball2_orientation'), ('mice_orientation', 'head_l_tube_orientation'), ('mice_orientation', 'body_platform_orientation'), ('mice_orientation', 'body_spout_orientation'), ('mice_orientation', 'body_pp_ball1_orientation'), ('mice_orientation', 'body_pp_ball2_orientation'), ('mice_orientation', 'body_l_tube_orientation'), ('mice_orientation', 'head_center_orientation'), ('mice_orientation', 'body_center_orientation'), ('speed', 'speed_1f'), ('speed', 'speed_5f'), ('speed', 'speed_10f'), ('speed', 'speed_15f'), ('speed', 'speed_30f'), ('speed', 'speed_45f')]
feat2d_bk = [('l2_mice', 'snout-rightear'), ('l2_mice', 'snout-shoulder'), ('l2_mice', 'snout-spine'), ('l2_mice', 'snout-tailbase'), ('l2_mice', 'leftear-rightear'), ('l2_mice', 'leftear-shoulder'), ('l2_mice', 'leftear-spine'), ('l2_mice', 'leftear-tailbase'), ('l2_mice', 'rightear-shoulder'), ('l2_mice', 'rightear-spine'), ('l2_mice', 'rightear-tailbase'), ('l2_mice', 'shoulder-spine'), ('l2_mice', 'shoulder-tailbase'), ('l2_mice', 'spine-tailbase'), ('l2_mice_obj', 'snout-platform'), ('l2_mice_obj', 'snout-spout'), ('l2_mice_obj', 'snout-pp_ball1'), ('l2_mice_obj', 'snout-pp_ball2'), ('l2_mice_obj', 'snout-l_tube'), ('l2_mice_obj', 'snout-s_tube'), ('l2_mice_obj', 'spine-platform'), ('l2_mice_obj', 'spine-spout'), ('l2_mice_obj', 'spine-pp_ball1'), ('l2_mice_obj', 'spine-pp_ball2'), ('l2_mice_obj', 'spine-l_tube'), ('l2_mice_obj', 'spine-s_tube'), ('tristate', 'away'), ('tristate', 'hunt'), ('tristate', 'giveup'), ('bucket', 'center_x'), ('bucket', 'center_y'), ('bucket', 'major_axis'), ('bucket', 'minor_axis'), ('bucket', 'angle_rad'), ('post_processing', 'mean_head_x'), ('post_processing', 'mean_head_y'), ('mice_orientation', 'head_platform_orientation'), ('mice_orientation', 'head_spout_orientation'), ('mice_orientation', 'head_pp_ball1_orientation'), ('mice_orientation', 'head_pp_ball2_orientation'), ('mice_orientation', 'head_l_tube_orientation'), ('mice_orientation', 'head_s_tube_orientation'), ('mice_orientation', 'body_platform_orientation'), ('mice_orientation', 'body_spout_orientation'), ('mice_orientation', 'body_pp_ball1_orientation'), ('mice_orientation', 'body_pp_ball2_orientation'), ('mice_orientation', 'body_l_tube_orientation'), ('mice_orientation', 'body_s_tube_orientation'), ('mice_orientation', 'head_center_orientation'), ('mice_orientation', 'body_center_orientation'), ('speed', 'speed_1f'), ('speed', 'speed_5f'), ('speed', 'speed_10f'), ('speed', 'speed_15f'), ('speed', 'speed_30f'), ('speed', 'speed_45f')]
# flat_labels = ['no_axn','pvccap_intrxn', 'pvccap_investigate', 'pvccap_over','ppball_intrxn', 'ppball_investigate', 'ppball_over','ltube_intrxn', 'ltube_over', 'ltube_thru']
hier_labels = [['ltube_axn',  'ppball_axn',  'pvccap_axn',  'no_axn'],['pvccap_intrxn', 'pvccap_investigate', 'pvccap_over', 'pvccap_ride'],['ppball_intrxn', 'ppball_investigate', 'ppball_over', 'ppball_ride'],['ltube_intrxn', 'ltube_over', 'ltube_thru', 'ltube_ride']]
# plot_label = ['ltube_intrxn', 'ltube_over', 'ltube_thru', 'ppball_intrxn', 'ppball_investigate', 'ppball_over', 'pvccap_intrxn', 'pvccap_investigate', 'pvccap_over', 'no_axn']
flat_labels = ['ltube_intrxn', 'ltube_over', 'ltube_thru', 'ppball_intrxn', 'ppball_investigate', 'ppball_over', 'pvccap_intrxn', 'pvccap_investigate', 'pvccap_over', 'no_axn']

def column_labels():
    return features, flat_labels, hier_labels

class model_xgb:
    __name__ = "XGB"
    def __init__(self, params):
        xgb_params = {
            'learning_rate': params['learning_rate'],
            'max_depth': int(params['max_depth']),
            'max_leaves': int(params['max_leaves']),
            'min_child_weight': params['min_child_weight'],
            'subsample': params['subsample'],
            'colsample_bytree': params['colsample_bytree'],
            'gamma': params['gamma'],
            'n_estimators': int(params['n_estimators']),
            'random_state': lucky_number
        }
        self.upper = None
        self.lower = None
        self.model = xgboost.XGBClassifier(**xgb_params)
    def fit(self, X_train, y_train):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_train.shape[1] != len(self.upper):
            raise ValueError(f"X_train shape {X_train.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        self.model.fit(X_train, y_train)
    def predict(self, X_test):
        return self.model.predict(X_test)
    def predict_proba(self, X_test):
        return self.model.predict_proba(X_test)
    def set_normal_coeff(self, upper, lower):
        self.upper = upper
        self.lower = lower
    def normalize(self, col):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        for i in range(col.shape[1]):
            # Check if denominator is zero to avoid division by zero
            denominator = self.upper[i] - self.lower[i]
            if denominator == 0:
                col[:,i] = 0  # Set to 0 if no range
            else:
                col[:,i] = (col[:,i] - self.lower[i]) / denominator
            col[:,i] = col[:,i].clip(0, 1)
            col[:,i] = np.nan_to_num(col[:,i], nan=-2)
        return col

    
class model_logreg:
    __name__ = "LogReg"
    def __init__(self, params):
        solver_key = ['liblinear', 'saga', 'newton-cg']
        penalty_key = ['l1', 'l2']
        self.model = LogisticRegression(
            penalty=penalty_key[params['penalty']],  # Penalty type (l1, l2, etc.)
            C=params['C'],              # Inverse regularization strength
            solver=solver_key[params['solver']],    # Solver (liblinear for l1, etc.)
            max_iter=1000,               # Increase max_iter to ensure convergence
            n_jobs=-1,
            random_state=lucky_number
        )
        self.upper = None
        self.lower = None
    def fit(self, X_train, y_train):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_train.shape[1] != len(self.upper):
            raise ValueError(f"X_train shape {X_train.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        self.model.fit(X_train, y_train)
    def predict(self, X_test):
        return self.model.predict(X_test)
    def predict_proba(self, X_test):
        return self.model.predict_proba(X_test)
    def set_normal_coeff(self, upper, lower):
        if upper.shape[0] != lower.shape[0]:
            raise ValueError("Upper and lower bounds must have the same length")
        self.upper = upper
        self.lower = lower
    def normalize(self, col):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        for i in range(col.shape[1]):
            # Check if denominator is zero to avoid division by zero
            denominator = self.upper[i] - self.lower[i]
            if denominator == 0:
                col[:,i] = 0  # Set to 0 if no range
            else:
                col[:,i] = (col[:,i] - self.lower[i]) / denominator
            col[:,i] = col[:,i].clip(0, 1)
            col[:,i] = np.nan_to_num(col[:,i], nan=-2)
        return col

class model_rf:
    __name__ = "RandomForest"
    def __init__(self, params):
        max_features_key = ['sqrt', 'log2']
        criterion_key = ['gini', 'entropy']
        self.model = RandomForestClassifier(
            n_estimators=int(params['n_estimators']),
            max_depth=int(params['max_depth']),
            min_samples_split=int(params['min_samples_split']),
            min_samples_leaf=int(params['min_samples_leaf']),
            max_features=max_features_key[params['max_features']],
            criterion=criterion_key[params['criterion']],
            bootstrap=params['bootstrap']==1,
            random_state=lucky_number,
            n_jobs=-1
        )
        self.upper = None
        self.lower = None
    def fit(self, X_train, y_train):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_train.shape[1] != len(self.upper):
            raise ValueError(f"X_train shape {X_train.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        self.model.fit(X_train, y_train)
    def predict(self, X_test):
        return self.model.predict(X_test)
    def predict_proba(self, X_test):
        return self.model.predict_proba(X_test)
    def set_normal_coeff(self, upper, lower):
        self.upper = upper
        self.lower = lower
    def normalize(self, col):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        for i in range(col.shape[1]):
            # Check if denominator is zero to avoid division by zero
            denominator = self.upper[i] - self.lower[i]
            if denominator == 0:
                col[:,i] = 0  # Set to 0 if no range
            else:
                col[:,i] = (col[:,i] - self.lower[i]) / denominator
            col[:,i] = col[:,i].clip(0, 1)
            col[:,i] = np.nan_to_num(col[:,i], nan=-2)
        return col


def hp_objective(M_model, train_x, train_y, test_x, test_y):
    M_model.set_normal_coeff(np.nanmax(train_x), np.nanmin(train_x))
    train_x = M_model.normalize(train_x)
    train_y = np.argmax(train_y, axis=1)
    M_model.fit(train_x, train_y)
    test_x = M_model.normalize(test_x)
    y_pred = M_model.predict(test_x)
    score = np.sum(y_pred == test_y) / len(test_y)
    return {'loss': -score, 'status': 'ok'}

class feature_eliminator:
    def __init__(self):
        self.clf = ExtraTreesClassifier(n_estimators=50, random_state=lucky_number)
        self.select_model = None
    
    def fit(self, X, y):
        self.clf.fit(X, y)
        self.select_model = SelectFromModel(self.clf, prefit=True)
        return self.clf.feature_importances_, SelectFromModel(self.clf, prefit=True)
    
    def transform(self, X):
        return self.select_model.transform(X)
    
class MLP:
    __name__ = "MLP"
    def __init__(self, hidden_dim=64, input_dim=None, output_dim=None):
        self.model = None
        self.upper = None
        self.lower = None
        self.input_dim = output_dim
        self.output_dim = input_dim
        self.hidden_dim = hidden_dim
    def set_normal_coeff(self, upper, lower):
        # print(upper.shape)
        if self.input_dim is None:
            self.input_dim = upper.shape[0]
        if upper.shape[0] != lower.shape[0] or upper.shape[0] != self.input_dim:
            raise ValueError("Upper and lower bounds must have the same length as input_dim")
        self.upper = upper
        self.lower = lower
    def normalize(self, col):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        for i in range(col.shape[1]):
            # Check if denominator is zero to avoid division by zero
            denominator = self.upper[i] - self.lower[i]
            if denominator == 0:
                col[:,i] = 0
            else:
                col[:,i] = (col[:,i] - self.lower[i]) / denominator
            col[:,i] = col[:,i].clip(0, 1)
            col[:,i] = np.nan_to_num(col[:,i], nan=-2)
        return col
    def fit(self, X_train, y_train):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_train.shape[1] != len(self.upper):
            raise ValueError(f"X_train shape {X_train.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        if self.input_dim != X_train.shape[1]:
            raise ValueError(f"Input dimension {self.input_dim} does not match X_train shape {X_train.shape[1]}")
        if self.output_dim is None:
            self.output_dim = len(np.unique(y_train))
        if self.output_dim != len(np.unique(y_train)):
            raise ValueError(f"Output dimension {self.output_dim} does not match number of unique labels {len(np.unique(y_train))}")
        
        from sklearn.neural_network import MLPClassifier
        self.model = MLPClassifier(hidden_layer_sizes=(self.hidden_dim,), max_iter=1000, random_state=lucky_number)
        self.model.fit(X_train, y_train)
    def predict(self, X_test):
        if self.model is None:
            raise ValueError("Model not fitted yet")
        return self.model.predict(X_test)
    def predict_proba(self, X_test):
        if self.model is None:
            raise ValueError("Model not fitted yet")
        return self.model.predict_proba(X_test)
    
    
class MoE:
    __name__ = "MoE"
    def __init__(self, num_experts=1, hidden_dim=64, input_dim=None, output_dim=None):
        self.experts = [MLP(hidden_dim=hidden_dim) for _ in range(num_experts)]
        self.gating_network = MLP(hidden_dim=hidden_dim)
        self.upper = None
        self.lower = None
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
    
    def set_normal_coeff(self, upper, lower):
        if self.input_dim is None:
            self.input_dim = upper.shape[0]
        if upper.shape[0] != lower.shape[0] or upper.shape[0] != self.input_dim:
            raise ValueError("Upper and lower bounds must have the same length as input_dim")
        self.upper = upper
        self.lower = lower
        for expert in self.experts:
            expert.set_normal_coeff(upper, lower)
        self.gating_network.set_normal_coeff(upper, lower)
        
    def normalize(self, col):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        for i in range(col.shape[1]):
            # Check if denominator is zero to avoid division by zero
            denominator = self.upper[i] - self.lower[i]
            if denominator == 0:
                col[:,i] = 0
            else:
                col[:,i] = (col[:,i] - self.lower[i]) / denominator
            col[:,i] = col[:,i].clip(0, 1)
            col[:,i] = np.nan_to_num(col[:,i], nan=-2)
        return col
    
    def fit(self, X_train, y_train):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_train.shape[1] != len(self.upper):
            raise ValueError(f"X_train shape {X_train.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        
        # Set output_dim if not already set
        if self.output_dim is None:
            self.output_dim = len(np.unique(y_train))
        
        # Set output_dim for all experts and gating network
        for expert in self.experts:
            expert.output_dim = self.output_dim
            expert.fit(X_train, y_train)
        
        self.gating_network.output_dim = self.num_experts
        self.gating_network.fit(X_train, np.random.randint(0, self.num_experts, size=len(y_train)))
    
    def predict_proba(self, X_test, smoothing=False):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_test.shape[1] != len(self.upper):
            raise ValueError(f"X_test shape {X_test.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        if self.output_dim is None:
            raise ValueError("Model not fitted yet - output_dim not set")
        
        gating_probs = self.gating_network.predict_proba(X_test)
        predictions = np.zeros((X_test.shape[0], self.output_dim))
        
        for i, expert in enumerate(self.experts):
            expert_preds = expert.predict_proba(X_test)
            predictions += gating_probs[:, i].reshape(-1, 1) * expert_preds
            
        if smoothing:
            from scipy.ndimage import gaussian_filter1d
            predictions = gaussian_filter1d(predictions, 1, axis=-1, mode="nearest", radius=3)
        
        return predictions
    
    def predict(self, X_test, smoothing=False):
        return np.argmax(self.predict_proba(X_test, smoothing=smoothing), axis=1)

class TransformerModel(nn.Module if nn is not None else object):
    def __init__(self, input_dim, output_dim, num_layers, num_heads, hidden_dim, forward_method, rotation):
        if nn is None:
            raise ImportError("torch is required to initialize TransformerModel")
        super(TransformerModel, self).__init__()
        self.d_model = 128  # Fixed dimension for transformer
        self.input_upscaler = nn.Linear(input_dim, self.d_model)
        self.transformer = nn.Transformer(
            d_model=self.d_model,
            nhead=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=hidden_dim,
            batch_first=True,
            dropout=0
        )
        self.fc = nn.Linear(self.d_model, output_dim)
        self.forward_method = forward_method
        self.rotation = rotation
        
    def get_sinusoidal_position_encoding(self, n_position, d_model):
        import math
        # Initialize the position encoding matrix
        position_encoding = torch.zeros(n_position, d_model)

        # Calculate the position indices and the dimension indices
        position = torch.arange(0, n_position, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) *
                            -(math.log(10000.0) / d_model))

        # Apply the sinusoidal functions
        position_encoding[:, 0::2] = torch.sin(position * div_term)
        position_encoding[:, 1::2] = torch.cos(position * div_term)
        del math, position, div_term  # Clean up to save memory

        return position_encoding
    
    def apply_feature_rotation(self, x):
        rot_dim = (x.size(-1) // 2) * 2
        if rot_dim == 0:
            return x
        x_rot = x[..., :rot_dim]
        x_even = x_rot[..., 0::2]
        x_odd = x_rot[..., 1::2]
        idx = torch.arange(x_even.size(-1), device=x.device, dtype=x.dtype)
        theta = 1.0 / (10000 ** (idx / max(x_even.size(-1), 1)))
        cos_theta = torch.cos(theta).view(1, 1, -1)
        sin_theta = torch.sin(theta).view(1, 1, -1)
        rotated_even = x_even * cos_theta - x_odd * sin_theta
        rotated_odd = x_even * sin_theta + x_odd * cos_theta
        rotated = torch.stack((rotated_even, rotated_odd), dim=-1).reshape_as(x_rot)
        if rot_dim == x.size(-1):
            return rotated
        return torch.cat((rotated, x[..., rot_dim:]), dim=-1)
        
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.input_upscaler(x)
        
        if self.forward_method == 'sinusoidal':
            # Apply sinusoidal position encoding
            pos_encoding = self.get_sinusoidal_position_encoding(x.size(1), self.d_model)
            pos_encoding = pos_encoding.unsqueeze(0).expand(x.size(0), -1, -1).to(x.device)
            x = x + pos_encoding
        if self.rotation:
            x = self.apply_feature_rotation(x)
        

        x = self.transformer(x, x)
        x = x.mean(dim=1)
        x = self.fc(x)
        return x
    
class Transformer:
    __name__ = "Transformer"
    def __init__(self, input_dim=None, output_dim=None, num_layers=2, num_heads=4, hidden_dim=512, forward_method='sinusoidal', rotation=False):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.forward_method = forward_method
        self.rotation = rotation
        self.model = None
        self.upper = None
        self.lower = None
        
    def set_normal_coeff(self, upper, lower):
        if self.input_dim is None:
            self.input_dim = upper.shape[0]
        if upper.shape[0] != lower.shape[0] or upper.shape[0] != self.input_dim:
            raise ValueError("Upper and lower bounds must have the same length as input_dim")
        self.upper = upper
        self.lower = lower

    def normalize(self, col):
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        for i in range(col.shape[1]):
            denominator = self.upper[i] - self.lower[i]
            if denominator == 0:
                col[:,i] = 0
            else:
                col[:,i] = (col[:,i] - self.lower[i]) / denominator
            col[:,i] = col[:,i].clip(0, 1)
            col[:,i] = np.nan_to_num(col[:,i], nan=-2)
        return col
    
    def build_model(self):
        if torch is None or nn is None:
            raise ImportError("torch is required to build the Transformer model")
        
        self.model = TransformerModel(
            self.input_dim, 
            self.output_dim, 
            self.num_layers, 
            self.num_heads, 
            self.hidden_dim,
            self.forward_method,
            self.rotation
        )
        return self.model
    
    def fit(self, X_train, y_train, epochs=100, lr=0.001):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        if self.output_dim is None:
            self.output_dim = len(np.unique(y_train))
        if self.upper is None or self.lower is None:
            raise ValueError("Normalization coefficients not set")
        if X_train.shape[1] != len(self.upper):
            raise ValueError(f"X_train shape {X_train.shape[1]} does not match normalization coefficients length {len(self.upper)}")
        
        if self.model is None:
            self.build_model()
        
        # Convert to tensors
        X_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_tensor = torch.tensor(y_train, dtype=torch.long)
        
        # Set random seed for reproducibility
        torch.manual_seed(lucky_number)
        np.random.seed(lucky_number)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
    
    def predict(self, X_test):
        import torch
        
        if self.model is None:
            raise ValueError("Model not fitted yet")
        
        X_tensor = torch.tensor(X_test, dtype=torch.float32)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1)
        
        return predictions.numpy()
    
    def predict_proba(self, X_test):
        import torch
        import torch.nn.functional as F
        
        if self.model is None:
            raise ValueError("Model not fitted yet")
        
        X_tensor = torch.tensor(X_test, dtype=torch.float32)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = F.softmax(outputs, dim=1)
        
        return probabilities.numpy()

def _get_animal_col(data):
    for col in (('basic_info', 'animal_id'), ('basic_info', 'animal'), 'animal_id', 'animal'):
        if col in data.columns:
            return col
    raise KeyError("No animal identifier column found (expected basic_info/animal_id or basic_info/animal)")

def get_training_set(selected, y_label, video=True):
    folder = os.path.dirname(os.path.abspath(__file__))
    data = pd.read_pickle(os.path.join(folder, 'training.pkl'))
    animal_col = _get_animal_col(data)
    if video:
        training_set = data[~(data[('basic_info', 'striped_video_fn')] == selected)]
    else:
        training, _ = selected
        training_set = pd.DataFrame()
        for animal in training:
            training_set = pd.concat([training_set, data[data[animal_col] == animal]])

    # y_label = flat_labels
    training_set = pd.concat([training_set[training_set[('truth',action)]==1] for action in y_label])
    training_set_pd = pd.DataFrame()
    for action in y_label:
        action_pd = training_set[training_set[('truth',action)]==1] 
        for naction in y_label:
            if naction != action:
                action_pd.loc[:, ('truth', naction)] = False
        training_set_pd = pd.concat([training_set_pd, action_pd])
    training_set_pd = training_set_pd.sample(frac=1)
    return training_set_pd[feat2d].to_numpy(), training_set_pd[[('truth', action) for action in y_label]].to_numpy().argmax(axis=1)

def safe_label(label):
    try:
        label = int(label)
        if label >= len(hier_labels):
            label = flat_labels
        else:
            label = hier_labels[label]
    except:
        pass
    return label

def get_testing_set(selected, y_label, video=True):
    folder = os.path.dirname(os.path.abspath(__file__))
    data = pd.read_pickle(os.path.join(folder, 'training.pkl'))
    animal_col = _get_animal_col(data)
    if video:
        testing_set = data[(data[('basic_info', 'striped_video_fn')] == selected)]
    else:
        _, testing = selected
        testing_set = data[data[animal_col]==testing]
        
    y_label = safe_label(y_label)
        
    matching_rows = pd.concat([testing_set[testing_set[('truth',action)]==1] for action in y_label])
    matching_rows = matching_rows.drop_duplicates()
    testing_set = testing_set[testing_set.index.isin(matching_rows.index)]
    testing_set = testing_set.drop_duplicates()
    return testing_set[feat2d].to_numpy(), testing_set[[('truth', action) for action in y_label]].to_numpy()

def reset(selected, y_label, values, video=True, return_mask=False):
    y_label = safe_label(y_label)
    mask = get_mask(selected, y_label, video=video)
    N_false = np.sum(~mask)
    if N_false != values.shape[0]:
        raise ValueError("Length of values does not match number of dropped samples")
    if values.ndim == 1:
        result = np.zeros(len(mask))
        result[~mask] = values
    else:
        result = np.zeros((len(mask), values.shape[1]))
        result[~mask] = values
    if return_mask:
        return result, mask
    return result

def get_mask(selected, y_label, video=True):
    folder = os.path.dirname(os.path.abspath(__file__))
    data = pd.read_pickle(os.path.join(folder, 'training.pkl'))
    animal_col = _get_animal_col(data)
    if video:
        testing_set = data[(data[('basic_info', 'striped_video_fn')] == selected)]
    else:
        _, testing = selected
        testing_set = data[data[animal_col]==testing]
    
    y_label = safe_label(y_label)
    
    matching_rows = pd.concat([testing_set[testing_set[('truth',action)]==1] for action in y_label])
    matching_rows = matching_rows.drop_duplicates()
    
    mask = ~testing_set.index.isin(matching_rows.index)
    return mask

def plotter(prediction, plt, **kwargs):
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score
    import matplotlib
    matplotlib.use('Agg')
    test_y = kwargs.get('test_y', None)
    y_label = kwargs.get('y_label')
    y_label = safe_label(y_label)
    if test_y is None:
        selected = kwargs.get('selected')
        video = kwargs.get('video', True)
        _, test_y = get_testing_set(selected, y_label, video=video)
        del _
    
    if prediction.ndim > 1 and prediction.shape[1] > 1:
        prediction = np.argmax(prediction, axis=1)
    
    test_y2 = np.argmax(test_y, axis=1)
    test_y2 = np.where(test_y[np.arange(len(prediction)), prediction] == 1, prediction, test_y2)
    labels = [y_label[i] for i in range(len(y_label))]
    bal = balanced_accuracy_score(test_y2, prediction)
    cm = confusion_matrix(test_y2, prediction)
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # Ensure cm is the correct size
    if cm.shape[0] != len(y_label) or cm.shape[1] != len(y_label):
        cm_new = np.zeros((len(y_label), len(y_label)))
        unique_labels = np.unique(np.concatenate([test_y2, prediction]))
        for i, true_label in enumerate(unique_labels):
            for j, pred_label in enumerate(unique_labels):
                if true_label < len(y_label) and pred_label < len(y_label):
                    cm_new[true_label, pred_label] = cm[i, j]
        cm = cm_new
    plt.figure(figsize=(10, 8))
    label_colors = []
    for label in labels:
        if 'ltube' in label:
            label_colors.append('green')
        elif 'ppball' in label:
            label_colors.append('purple')
        elif 'pvccap' in label:
            label_colors.append('orange')
        else:
            label_colors.append('black')
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.YlGnBu, vmin=0, vmax=1)
    plt.xticks(ticks=range(len(labels)) ,labels=labels, rotation=45, ha='right')
    plt.yticks(ticks=range(len(labels)) ,labels=labels, rotation=45)
    ax = plt.gca()
    for i, (xtick, ytick) in enumerate(zip(ax.get_xticklabels(), ax.get_yticklabels())):
        xtick.set_color(label_colors[i])
        ytick.set_color(label_colors[i])
    
    plt.grid(which="minor", color="w", linestyle='-', linewidth=3)
    plt.tick_params(which="minor", bottom=False, left=False)
    txts = []
    for k in range(len(labels)):
        for j in range(len(labels)):
            txt = plt.text(j, k, f"{cm[k, j]:.2f}", ha="center", va="center", color="black")
            txts.append(txt)
    plt.colorbar()
    plt.clim(0, 1)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    if kwargs.get('boxed', True):
        plt.gca().add_patch(plt.Rectangle((-0.5, -0.5), 3, 3, fill=False, edgecolor='green', lw=2))
        plt.gca().add_patch(plt.Rectangle((2.5, 2.5), 3, 3, fill=False, edgecolor='purple', lw=2))
        plt.gca().add_patch(plt.Rectangle((5.5, 5.5), 3, 3, fill=False, edgecolor='orange', lw=2))
    return cm, bal

def train(model, **kwargs):
    y_label = kwargs.get('y_label')
    y_label = safe_label(y_label)
    selected = kwargs.get('selected')
    video = kwargs.get('video', True)
    train_x, train_y = get_training_set(selected, y_label, video=video)
    test_x, test_y = get_testing_set(selected, y_label, video=video)
    model.set_normal_coeff(np.nanmax(train_x, axis=0), np.nanmin(train_x, axis=0))
    train_x = model.normalize(train_x)
    model.fit(train_x, train_y)
    test_x = model.normalize(test_x)
    y_proba = model.predict_proba(test_x)
    y_pred = np.argmax(y_proba, axis=1)
    if kwargs.get('reset', False):
        y_pred = reset(selected, y_label, y_pred, video=video)
        y_proba = reset(selected, y_label, y_proba, video=video)
    if kwargs.get('test_y', False):
        return y_pred, y_proba, test_y
    return y_pred, y_proba

def balanced_accuracy(y_true, y_pred):
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score
    
    if y_pred.ndim > 1 and y_pred.shape[1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    test_y2 = np.argmax(y_true, axis=1)
    test_y2 = np.where(y_true[np.arange(len(y_pred)), y_pred] == 1, y_pred, test_y2)
    bal = balanced_accuracy_score(test_y2, y_pred)
    cm = confusion_matrix(test_y2, y_pred)
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    return bal, cm

def hierarchical_train(model, configs, selected, video, **kwargs):
    models = []
    y_preds = []
    y_probas = []
    y_tests = []
    bals = []
    cms = []
    from copy import deepcopy as cdc
    for i in range(4):
        this_model = cdc(model)
        this_model = this_model(configs[i])
        y_label = safe_label(i)
        train_x, train_y = get_training_set(selected, y_label, video=video)
        test_x, test_y = get_testing_set(selected, y_label, video=video)
        this_model.set_normal_coeff(np.nanmax(train_x, axis=0), np.nanmin(train_x, axis=0))
        train_x = this_model.normalize(train_x)
        this_model.fit(train_x, train_y)
        test_x = this_model.normalize(test_x)
        y_proba = this_model.predict_proba(test_x)
        bal, cm = balanced_accuracy(test_y, np.argmax(y_proba, axis=1))
        if kwargs.get('reset', False):
            y_proba = reset(selected, y_label, y_proba, video=video)
        y_pred = np.argmax(y_proba, axis=1)
        y_preds.append(y_pred)
        y_probas.append(y_proba)
        models.append(this_model)
        y_tests.append(test_y)
        bals.append(bal)
        cms.append(cm)
    prob = combine(y_probas, binary=kwargs.get('binary', False))
    if kwargs.get('test_y', False):
        return models, y_preds, y_probas, prob, y_tests
    if kwargs.get('bals', False):
        return models, y_preds, y_probas, prob, bals, cms
    return models, y_preds, y_probas, prob

def combine(probs, binary=False):
    if type(probs) is dict:
        general = probs['0']
        pvccap = probs['1']
        ppball = probs['2']
        ltube = probs['3']
    else:
        general = probs[0]
        pvccap = probs[1]
        ppball = probs[2]
        ltube = probs[3]
    if binary:
        binary_general = np.argmax(general, axis=1)+6
        binary_pvccap = np.argmax(pvccap, axis=1)+6
        binary_ppball = np.argmax(ppball, axis=1)+3
        binary_ltube = np.argmax(ltube, axis=1)
        binary_general[binary_general==6] = binary_ltube[binary_general==6]
        binary_general[binary_general==7] = binary_ppball[binary_general==7]
        binary_general[binary_general==8] = binary_pvccap[binary_general==8]
        return binary_general
    else:
        ltube = ltube*general[:,0].reshape(-1,1)
        ppball = ppball*general[:,1].reshape(-1,1)
        pvccap = pvccap*general[:,2].reshape(-1,1)
        outputs = np.concatenate((ltube, ppball, pvccap, general[:,3].reshape(-1,1)), axis=1)
        return outputs
