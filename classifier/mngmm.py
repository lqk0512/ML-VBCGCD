from math import log
import numpy as np
import jax.numpy as jnp
import jax.nn as jnn
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI
from numpyro.infer import Trace_ELBO
import optax
from jax import random
import jax

from numpyro.infer.autoguide import AutoMultivariateNormal

from torch.utils.tensorboard import SummaryWriter

from numpy import save

from sklearn.decomposition import PCA
from sklearn.decomposition import FactorAnalysis

from collections import defaultdict

import copy

from prettytable import PrettyTable


from tqdm import tqdm

# def make_spd(covs, eps=1e-4):
#     """Construct positive diagonal covariance matrices."""
#     diag = jnp.diagonal(covs, axis1=-2, axis2=-1)
#     diag = jax.nn.softplus(diag) + eps
#     return jax.vmap(jnp.diag)(diag)
def make_spd(cov, eps=1e-4):
    cov = 0.5 * (cov + jnp.swapaxes(cov, -1, -2))

    eigvals, eigvecs = jnp.linalg.eigh(cov)
    eigvals = jnp.maximum(eigvals, eps)

    cov_spd = (
        eigvecs * eigvals[..., None, :]
    ) @ jnp.swapaxes(eigvecs, -1, -2)

    return 0.5 * (cov_spd + jnp.swapaxes(cov_spd, -1, -2))

def make_cholesky(raw, eps=1e-4):
    # Chỉ giữ phần tam giác dưới
    L = jnp.tril(raw, k=-1)

    # Ép đường chéo dương bằng softplus
    raw_diag = jnp.diagonal(raw, axis1=-2, axis2=-1)
    positive_diag = jnn.softplus(raw_diag) + eps

    idx = jnp.arange(raw.shape[-1])
    L = L.at[..., idx, idx].set(positive_diag)

    return L


def cholesky_to_cov(L):
    return L @ jnp.swapaxes(L, -1, -2)

class MNGMMClassifier():

    def __init__(self, num_dim, num_classes, with_early_stop):
        self.num_dim = num_dim
        self.num_classes = num_classes

        self.pca = None

        self.global_params = None

        self.label_offset = 0

        self.with_early_stop = with_early_stop


    def update_dir_infos(self, log_dir = "logs/", save_dir = "saved_models/"):
        self.writer = SummaryWriter(log_dir)
        self.save_dir = save_dir

    def init_parameters(self, n_epochs, lr, log_dir, save_dir, batch_size, increment=10, base=50, scaling_factor=1.2, use_correct_scaling_factor=True, early_stop_ratio=0):

        self.num_steps = n_epochs

        self.init_lr = lr

        self.batch_size = batch_size
        self.save_dir = save_dir

        self.writer = SummaryWriter(log_dir)

        self.increment = increment

        self.num_base = base

        self.scaling_factor = scaling_factor

        self.use_correct_scaling_factor = use_correct_scaling_factor

        self.early_stop_ratio = early_stop_ratio


    # def model(self, X, y=None, num_classes=2, global_params=None, **kwargs):
    #     num_features = X.shape[1]

    #     if global_params is None:
    #         class_means = numpyro.param(
    #             "class_means", jnp.zeros((num_classes, num_features))
    #         )
    #         class_covs = numpyro.param(
    #             "class_covs",
    #             jnp.stack([jnp.eye(num_features)] * num_classes),
    #         )
    #     else:
    #         class_means = numpyro.param(
    #             "class_means", global_params["class_means"]
    #         )
    #         class_covs = numpyro.param(
    #             "class_covs", global_params["class_covs"]
    #         )

    #     batch_size = min(self.batch_size, X.shape[0])

    #     with numpyro.plate(
    #         "batch", X.shape[0], subsample_size=batch_size
    #     ) as ind:
    #         X_batch = X[ind]
    #         y_batch = y[ind] if y is not None else None

    #         if y_batch is not None:
    #             class_covs_spd = make_spd(class_covs)

    #             base_dist = dist.MultivariateNormal(
    #                 loc=class_means[y_batch],
    #                 covariance_matrix=class_covs_spd[y_batch],
    #             )

    #             numpyro.sample("obs", base_dist, obs=X_batch)
    def model(self, X, y=None, num_classes=2, global_params=None, **kwargs):
        num_features = X.shape[1]

        if global_params is None:
            class_means = numpyro.param(
                "class_means",
                jnp.zeros((num_classes, num_features)),
            )

            init_diag = jnp.log(jnp.expm1(1.0 - 1e-4))
            init_tril = jnp.broadcast_to(
                jnp.eye(num_features) * init_diag,
                (num_classes, num_features, num_features),
            )

            class_covs_tril = numpyro.param(
                "class_covs_tril", init_tril
            )

        else:
            class_means = numpyro.param(
                "class_means", global_params["class_means"]
            )

            class_covs_tril = numpyro.param(
                "class_covs_tril", global_params["class_covs_tril"]
            )

        L = make_cholesky(class_covs_tril)
        batch_size = min(self.batch_size, X.shape[0])

        with numpyro.plate(
            "batch", X.shape[0], subsample_size=batch_size
        ) as ind:
            X_batch = X[ind]
            y_batch = y[ind] if y is not None else None

            if y_batch is not None:
                base_dist = dist.MultivariateNormal(
                    loc=class_means[y_batch],
                    scale_tril=L[y_batch],
                )
                numpyro.sample("obs", base_dist, obs=X_batch)


    def run_inference(self, X, y, test_X, test_y, log_prefix="", use_correct_scaling_factor=False):

        init_lr = self.init_lr

        scheduler = optax.join_schedules(
            schedules=[
                optax.linear_schedule(init_value=init_lr, end_value=init_lr*10, transition_steps=100),
                optax.exponential_decay(init_value=init_lr*10, transition_steps=500, decay_rate=0.85),
            ],
            boundaries=[100]
        )

        self.guide = lambda *args, **kwargs: None

        print("Initializing model")

        optimizer = numpyro.optim.optax_to_numpyro(optax.adam(scheduler))

        self.svi = SVI(self.model, guide=self.guide, optim=optimizer, loss=Trace_ELBO())

        self.svi_state = self.svi.init(random.PRNGKey(0), X = X, y= y, num_classes=self.num_classes, global_params=self.global_params)

        last_state = None

        for step in tqdm(range(self.num_steps)):

            early_stop_flag, dets = self.calculate_metrics_on_covariances(self.svi.get_params(self.svi_state), increment=self.increment, use_correct_scaling_factor=use_correct_scaling_factor)

            if(self.with_early_stop & early_stop_flag & (last_state is not None) & (step > 1/3 * self.num_steps)):

                self.svi_state = last_state

                early_stop_flag, dets = self.calculate_metrics_on_covariances(self.svi.get_params(self.svi_state), increment=self.increment, use_correct_scaling_factor=use_correct_scaling_factor)
                correct, total, acc = self.calculate_acc(self.svi.get_params(self.svi_state), X, y)
                correct_test, total_test, acc_test = self.calculate_acc(self.svi.get_params(self.svi_state), test_X, test_y)

                self.writer.add_scalar(f"{log_prefix}/Accuracy/train", acc, step) 

                self.writer.add_scalar(f"{log_prefix}/Accuracy/test", acc_test, step)

                self.writer.add_scalar(f"{log_prefix}/LastCovariance/det_0", dets[0].item(), step)

                self.writer.add_scalar(f"{log_prefix}/Covariance/det_0", dets[1].item(), step)

                print(f"Step {step}: loss = {loss:.4f}, train_acc = {correct}/{total}, {acc:.2f}%,",
                      f" test_acc = {correct_test}/{total_test}, {acc_test:.2f}%, last_cov = {dets[0].item()}, cov = {dets[1].item()}, early_stop_flag = {early_stop_flag}")

                break

            last_state = self.svi_state

            self.svi_state, loss = self.svi.update(self.svi_state, X= X, y=y, num_classes=self.num_classes, covs_dets =dets)

            self.writer.add_scalar(f"{log_prefix}/Loss/train", loss.item(), step) 
            
            if step % 100 == 0:
                correct, total, acc = self.calculate_acc(self.svi.get_params(self.svi_state), X, y)
                correct_test, total_test, acc_test = self.calculate_acc(self.svi.get_params(self.svi_state), test_X, test_y)

                self.writer.add_scalar(f"{log_prefix}/Accuracy/train", acc, step) 

                self.writer.add_scalar(f"{log_prefix}/Accuracy/test", acc_test, step)

                self.writer.add_scalar(f"{log_prefix}/LastCovariance/det_0", dets[0].item(), step)

                self.writer.add_scalar(f"{log_prefix}/Covariance/det_1", dets[1].item(), step)

                print(f"Step {step}: loss = {loss:.4f}, train_acc = {correct}/{total}, {acc:.2f}%,",
                      f" test_acc = {correct_test}/{total_test}, {acc_test:.2f}%, last_cov = {dets[0].item()}, cov = {dets[1].item()}")

            # if jnp.isnan(loss):
            #     print("Early stopping du to loss is NaN")
            #     self.svi_state = last_state
            #     break
            if not bool(jnp.isfinite(loss)):
                print(f"Early stopping: non-finite loss at step {step}: {loss}")
                self.svi_state = last_state
                break

            prev_loss = loss

        return self.svi.get_params(self.svi_state)


    def pre_processing(self, features, labels):
        if self.pca is None:
            self.pca = PCA(n_components=self.num_dim)
            # print("[PCA DEBUG] features.shape:", features.shape)
            # print("[PCA DEBUG] labels.shape:", labels.shape)
            # print("[PCA DEBUG] n_components:", self.pca.n_components)
            features = self.pca.fit_transform(features)
        else:
            features = self.pca.transform(features)
        return features, labels


    def train(self, features, labels, test_features, test_labels, current_stage):
        features, labels = self.pre_processing(features, labels)
        test_features, test_labels = self.pre_processing(test_features, test_labels)

        labels = labels.astype(int)

        self.params = self.run_inference(jnp.array(features), jnp.array(labels), jnp.array(test_features), jnp.array(test_labels), log_prefix=f"stage_{current_stage}_Flearning", use_correct_scaling_factor=False)
        # means = np.asarray(self.params["class_means"])
        # covs = np.asarray(self.params["class_covs"])

        # print("\n[PARAM DEBUG] means shape:", means.shape)
        # print("[PARAM DEBUG] covs shape:", covs.shape)
        # print("[PARAM DEBUG] means finite:", np.isfinite(means).all())
        # print("[PARAM DEBUG] covs finite:", np.isfinite(covs).all())

        # for c, cov in enumerate(covs):
        #     if not np.isfinite(cov).all():
        #         print(f"[PARAM DEBUG] class {c}: covariance contains NaN/Inf")
        #         continue

        #     cov_sym = (cov + cov.T) / 2.0
        #     eigvals = np.linalg.eigvalsh(cov_sym)

        #     print(
        #         f"[PARAM DEBUG] class={c}, "
        #         f"min_eig={eigvals.min():.6e}, "
        #         f"max_eig={eigvals.max():.6e}, "
        #         f"diag_min={np.diag(cov_sym).min():.6e}, "
        #         f"diag_max={np.diag(cov_sym).max():.6e}"
        #     )

        pred_labels, _ =self._predict(jnp.array(features), self.params)

        if self.global_params is not None:

            novel_idx = pred_labels >= self.label_offset

            print(f"Number of Novel Samples: {novel_idx.sum()} / {len(features)}")

            self.writer.add_scalar(f"Number/NovelSamples", novel_idx.sum().item(), current_stage)
            self.writer.add_scalar(f"Number/TotalSamples", len(features), current_stage)

            features = features[novel_idx]
            labels = labels[novel_idx]

            self.params = self.run_inference(jnp.array(features), jnp.array(labels), jnp.array(test_features), jnp.array(test_labels), log_prefix=f"stage_{current_stage}_Slearning", use_correct_scaling_factor=self.use_correct_scaling_factor)
        
        self.global_params = copy.deepcopy(self.params)


    def calculate_acc(self, params, test_features, test_labels):

        pred_test_labels, _ = self._predict(jnp.array(test_features), params)

        correct = jnp.sum(pred_test_labels == test_labels).tolist()
        
        return correct, len(test_features), 100. * (correct / float(len(test_features)))

    def test(self, test_features, test_labels):

        test_features, test_labels = self.pre_processing(test_features, test_labels)

        pred_test_labels, _ = self._predict(jnp.array(test_features), self.params)

        correct = jnp.sum(pred_test_labels == test_labels).tolist()

        return correct, len(test_features), 100. * correct / float(len(test_features))

    # output the acc of training data
    # def _predict(self, X, params):
    #     class_means = params["class_means"]
    #     class_covs = make_spd(params["class_covs"])
    #     log_probs = []

    #     for i in range(class_means.shape[0]):
    #         mvn = dist.MultivariateNormal(class_means[i], class_covs[i])
    #         log_probs.append(mvn.log_prob(X))
        
    #     log_probs = jnp.stack(log_probs, axis=-1)
    #     return jnp.argmax(log_probs, axis=-1), log_probs
    def _predict(self, X, params):
        class_means = params["class_means"]
        L = make_cholesky(params["class_covs_tril"])

        log_probs = []

        for i in range(class_means.shape[0]):
            mvn = dist.MultivariateNormal(
                loc=class_means[i],
                scale_tril=L[i],
            )
            log_probs.append(mvn.log_prob(X))

        log_probs = jnp.stack(log_probs, axis=-1)
        return jnp.argmax(log_probs, axis=-1), log_probs

    def _set_label_offset(self, label_offset):
        self.label_offset = label_offset

    def _correct_scaling_factors(self, n, total):
        return jnp.sqrt((n) / (total + n))

    def calculate_metrics_on_covariances(self, params, increment, use_correct_scaling_factor):
        early_stop_flag = False

        if self.global_params is None:
            return early_stop_flag, [jnp.ones(1), jnp.ones(1)]

        L = make_cholesky(params["class_covs_tril"])
        global_L = make_cholesky(
            self.global_params["class_covs_tril"]
        )

        # log(det(Sigma)) = 2 * sum(log(diag(L)))
        logdets = 2.0 * jnp.sum(
            jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)),
            axis=-1,
        )

        global_logdets = 2.0 * jnp.sum(
            jnp.log(
                jnp.diagonal(global_L, axis1=-2, axis2=-1)
            ),
            axis=-1,
        )

        if not use_correct_scaling_factor:
            logdet_old = jnp.mean(global_logdets[:self.num_base])
            logdet_new = jnp.mean(
                logdets[
                    self.label_offset:self.label_offset + increment
                ]
            )
            scaling_factor = (
                self.label_offset + increment
            ) / self.num_base

        else:
            logdet_old = jnp.mean(
                global_logdets[:self.label_offset]
            )
            logdet_new = jnp.mean(
                logdets[
                    self.label_offset:self.label_offset + increment
                ]
            )
            scaling_factor = self._correct_scaling_factors(
                increment, self.label_offset
            )

        # So sánh tỷ lệ determinant trong miền log.
        log_scale = jnp.log(scaling_factor)

        if bool(jnp.isfinite(logdet_old)) and bool(
            jnp.isfinite(logdet_new)
        ):
            if logdet_old > 0:
                early_stop_flag = bool(
                    logdet_new > logdet_old + log_scale
                )
            elif logdet_old < 0:
                early_stop_flag = bool(
                    logdet_new < logdet_old - log_scale
                )

        # Trả log-determinant; cần đổi nhãn log nếu code log hiện tại
        # đang giả định đây là determinant thông thường.
        return early_stop_flag, [logdet_old, logdet_new]

    def run(self, features, labels, test_features, test_labels, current_stage, testing_set):

        self.train(features, labels, test_features, test_labels, current_stage)

        t = PrettyTable(['TestSet','Correct', 'Smaples', 'Accuracy'])

        correct, total, acc = self.test(testing_set['test_all']._x, testing_set['test_all']._y)
        t.add_row(["All", correct, total, acc])
        self.writer.add_scalar(f"Test/Accuracy/All", acc, current_stage)

        correct, total, acc = self.test(testing_set['test_old']._x, testing_set['test_old']._y)
        t.add_row(["Old", correct, total, acc])
        self.writer.add_scalar(f"Test/Accuracy/Old", acc, current_stage)

        correct, total, acc = self.test(test_features, test_labels)
        t.add_row(["Novel", correct, total, acc])
        self.writer.add_scalar(f"Test/Accuracy/Novel", acc, current_stage)

        correct, total, acc = self.test(testing_set['known_test']._x, testing_set['known_test']._y)
        t.add_row(["S0",correct, total, acc])
        self.writer.add_scalar(f"Test/Accuracy/S0", acc, current_stage)

        print(t)

        # save the class means , covariances and supports to numpy files
        # save(f"{self.save_dir}class_means.npy", np.array(self.params["class_means"]))
        # save(f"{self.save_dir}class_covariances.npy", np.array(self.params["class_covs"]))
        # Save class means and full covariance matrices
        class_means = self.params["class_means"]
        L = make_cholesky(self.params["class_covs_tril"])
        class_covs = L @ jnp.swapaxes(L, -1, -2)

        save(
            f"{self.save_dir}class_means.npy",
            np.array(class_means),
        )
        save(
            f"{self.save_dir}class_covariances.npy",
            np.array(class_covs),
        )

