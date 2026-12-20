from typing import Any, List, Set, Optional, Callable

import dgl
import torch as th
import pandas as pd
from pyprof import profile

from SCAD.config import SCADConfig
from SCAD.dataset import SCADDataset
from SCAD.evaluation_metrics import top_1_accuracy, top_2_accuracy, top_3_accuracy, top_k_accuracy, MAR, MRR, Precision_Recall_F1, get_evaluation_metrics_dict, get_rank
from SCAD.models.interface.loss import binary_classification_loss, cluster_loss, contrastive_loss, test_classification_loss
from failure_dependency_graph import FDGModelInterface, FDG


class SCADModuleProtocol(th.nn.Module):
    def forward(self, features: List[th.Tensor], graphs: List[dgl.DGLGraph]):
        raise NotImplementedError


class SCADModelInterface(FDGModelInterface[SCADConfig, SCADDataset]):
    def __init__(
            self, config: SCADConfig,
            get_model: Callable[[FDG, SCADConfig], SCADModuleProtocol],
    ):
        super().__init__(config)
        self._module = get_model(self.fdg, config)

        # temporary variables to save outputs
        self.preds_list: List[List[int]] = []
        self.labels_list: List[Set[int]] = []
        self.probs_list: List[List[float]] = []
        self._training_step_outputs = []
        self._validation_step_outputs = []
        self._test_step_outputs = []

    @property
    def module(self) -> th.nn.Module:
        return self._module

    def forward(self, *args, **kwargs) -> Any:
        return self.module(*args, **kwargs)

    def setup(self, stage: Optional[str] = None) -> None:
        self._train_dataset = SCADDataset(
            cdp=self.fdg,
            feature_extractor=self.metric_preprocessor,
            fault_ids=self.train_failure_ids * self.config.train_set_repeat,
            window_size=self.config.window_size,
            augmentation=self.config.augmentation,
            normal_data_weight=1. if self.config.augmentation else 0.,
            drop_edges_fraction=self.config.drop_FDG_edges_fraction,
            device=self.device,
        )
        self._validation_dataset = SCADDataset(
            cdp=self.fdg,
            feature_extractor=self.metric_preprocessor,
            fault_ids=self.validation_failure_ids,
            window_size=self.config.window_size,
            augmentation=False,
            drop_edges_fraction=self.config.drop_FDG_edges_fraction,
            device=self.device,
        )
        self._test_dataset = SCADDataset(
            cdp=self.fdg,
            feature_extractor=self.metric_preprocessor,
            fault_ids=self.test_failure_ids,
            window_size=self.config.window_size,
            augmentation=False,
            drop_edges_fraction=self.config.drop_FDG_edges_fraction,
            device=self.device,
        )
    
    def setup_test(self, stage: Optional[str] = None) -> None:
        self._train_dataset, self._validation_dataset = None, None
        self._test_dataset = SCADDataset(
            cdp=self.fdg,
            feature_extractor=self.metric_preprocessor,
            fault_ids=self.test_failure_ids,
            window_size=self.config.window_size,
            augmentation=False,
            drop_edges_fraction=self.config.drop_FDG_edges_fraction,
            device=self.device,
        )

    def get_collate_fn(self, batch_size: int):
        if batch_size is None:
            @profile
            def collate_fn(batch_data):
                features_list, label, failure_id, graph = batch_data
                return [v.type(th.float32) for v in features_list], label, failure_id, graph
        else:
            @profile
            def collate_fn(batch_data):
                feature_list_list, labels_list, failure_id_list, graph_list = tuple(map(list, zip(*batch_data)))
                features_list = list(map(lambda _: th.stack(_).float(), zip(*feature_list_list)))
                # (n_node_types, batch_size, n_metrics, window_size)
                labels = th.stack(labels_list, dim=0)
                # (batch_size,)
                return features_list, labels, th.tensor(failure_id_list), graph_list
        return collate_fn

    def configure_optimizers(self):
        optimizer = th.optim.Adam(
            self.parameters(), lr=self.config.init_lr, weight_decay=self.config.weight_decay
        )
        return {
            'optimizer': optimizer,
        }

    @profile
    def training_step(self, batch_data, batch_idx):
        features, labels, failure_ids, graphs = batch_data
        probs: th.Tensor
        agg_feat: th.Tensor
        probs, agg_feat = self.forward(features, graphs, True)
        loss1 = test_classification_loss(probs, labels)
        w0 = self.config.cfc_loss_weight[0]*loss1.detach()
        w1 = self.config.cfc_loss_weight[1]*loss1.detach()
        if self.config.cfc_loss == 'mhgl':
            loss2 = cluster_loss(agg_feat, probs, labels, self.fdg, w0, w1)
        elif self.config.cfc_loss == 'contrastive':
            loss2 = contrastive_loss(agg_feat, labels, self.fdg, w0, self.config.cfc_pair_num)
        else:
            loss2 = 0
        loss: th.Tensor = loss1 + loss2
        if hasattr(self.module, "regularization"):
            loss += self.module.regularization() * 1e-2
        if hasattr(self.module.feature_projector, 'rec_loss'):
            rec_loss = self.module.feature_projector.rec_loss
            loss += th.mean(rec_loss) * self.config.rec_loss_weight
        self.log("loss", loss)
        valid_idx = th.where(th.any(labels, dim=1))[0]
        output = {
            "loss": loss,
            "probs": probs.detach()[valid_idx],
            "labels": labels[valid_idx],
        }
        self._training_step_outputs.append(output)
        return output

    def on_train_epoch_end(self) -> None:
        outputs = self._training_step_outputs
        if not outputs:
            return
        probs = th.concat([out["probs"] for out in outputs])
        labels = th.concat([out["labels"] for out in outputs])
        label_list: List[Set[Any]] = [set(th.where(label >= 1)[0].tolist()) for label in labels]
        pred_list: List[List] = th.argsort(probs, dim=-1, descending=True).tolist()
        metrics = {
            "A@1": top_1_accuracy(label_list, pred_list),
            "A@2": top_2_accuracy(label_list, pred_list),
            "A@3": top_3_accuracy(label_list, pred_list),
            "A@5": top_k_accuracy(label_list, pred_list, k=5),
            "MAR": MAR(label_list, pred_list, max_rank=self.fdg.n_failure_instances),
        }
        self.log_dict(metrics)
        self._training_step_outputs.clear()

    @profile
    def validation_step(self, batch, batch_idx):
        features, labels, failure_ids, graphs = batch
        probs, agg_feat = self.forward(features, graphs, True)
        # loss1 = binary_classification_loss(probs, labels, gamma=0.,)
        loss1 = test_classification_loss(probs, labels)
        w0 = self.config.cfc_loss_weight[0]*loss1.detach()
        w1 = self.config.cfc_loss_weight[1]*loss1.detach()
        if self.config.cfc_loss == 'mhgl':
            loss2 = cluster_loss(agg_feat, probs, labels, self.fdg, w0, w1)
        elif self.config.cfc_loss == 'contrastive':
            loss2 = contrastive_loss(agg_feat, labels, self.fdg, w0, self.config.cfc_pair_num)
        else:
            loss2 = 0
        loss: th.Tensor = loss1 + loss2
        self.log("val_loss", loss)
        output = {
            "val_loss": loss,
            "probs": probs.detach(),
            "labels": labels,
        }
        self._validation_step_outputs.append(output)
        return output

    def on_validation_epoch_end(self) -> None:
        outputs = self._validation_step_outputs
        if not outputs:
            return
        probs = th.concat([out["probs"] for out in outputs])
        labels = th.concat([out["labels"] for out in outputs])
        label_list: List[Set[Any]] = [set(th.where(label >= 1)[0].tolist()) for label in labels]
        pred_list: List[List] = th.argsort(probs, dim=-1, descending=True).tolist()
        metrics = {
            "A@1": top_1_accuracy(label_list, pred_list),
            "A@2": top_2_accuracy(label_list, pred_list),
            "A@3": top_3_accuracy(label_list, pred_list),
            "A@5": top_k_accuracy(label_list, pred_list, k=5),
            "MAR": MAR(label_list, pred_list, max_rank=self.fdg.n_failure_instances),
        }
        self.log_dict(metrics)
        self._validation_step_outputs.clear()

    @profile
    def test_step(self, batch, batch_idx):
        features, labels, failure_ids, graphs = batch
        probs = self.forward(features, graphs)
        output = {
            "probs": probs.detach(),
            "labels": labels,
            "failure_ids": failure_ids.detach(),
        }
        self._test_step_outputs.append(output)
        return output

    def on_test_epoch_end(self) -> None:
        outputs = self._test_step_outputs
        if not outputs:
            return
        probs = th.concat([out["probs"] for out in outputs])
        labels = th.concat([out["labels"] for out in outputs])
        failure_ids = th.concat([out["failure_ids"] for out in outputs]).cpu().tolist()
        label_list: List[Set[Any]] = [set(th.where(label >= 1)[0].tolist()) for label in labels]
        pred_list: List[List] = th.argsort(probs, dim=-1, descending=True).tolist()
        self.labels_list = label_list
        self.preds_list = pred_list
        self.probs_list = probs.tolist()
        metrics = get_evaluation_metrics_dict(label_list, pred_list, self.fdg)
        self.log_dict(metrics)
        
        if len(self.drift_list) > 0:
            drift_list = self.drift_list
            drift_labels_list, drift_preds_list = [], []
            non_drift_labels_list, non_drift_preds_list = [], []
            for fault_id, labels, preds in zip(self.test_failure_ids, label_list, pred_list):
                if fault_id in drift_list:
                    drift_labels_list.append(labels)
                    drift_preds_list.append(preds)
                else:
                    non_drift_labels_list.append(labels)
                    non_drift_preds_list.append(preds)
            drift_metrics = get_evaluation_metrics_dict(drift_labels_list, drift_preds_list, self.fdg, prefix='drift')
            non_drift_metrics = get_evaluation_metrics_dict(non_drift_labels_list, non_drift_preds_list, self.fdg, prefix='non_drift')
            self.log_dict(drift_metrics)
            self.log_dict(non_drift_metrics)
            RCL_A3_down = (non_drift_metrics['non_drift_RCL_A@3'] - drift_metrics['drift_RCL_A@3']) / non_drift_metrics['non_drift_RCL_A@3']
            RCL_MAR_up = (drift_metrics['drift_RCL_MAR'] - non_drift_metrics['non_drift_RCL_MAR']) / non_drift_metrics['non_drift_RCL_MAR']
            FC_F1_down = (non_drift_metrics['non_drift_FC_F1'] - drift_metrics['drift_FC_F1']) / non_drift_metrics['non_drift_FC_F1']
            self.log_dict({
                'RCL_A@3_down': RCL_A3_down,
                "RCL_MAR_up": RCL_MAR_up,
                "FC_F1_down": FC_F1_down
            })
        detail_rows = []
        for fault_id, labels_, preds in zip(failure_ids, label_list, pred_list):
            ranks = get_rank(labels_, preds, self.fdg.n_failure_instances)
            detail_row = {
                "fault_id": int(fault_id),
                "is_drift": int(fault_id) in set(self.drift_list),
                "is_top1_correct": bool(preds[0] in labels_),
                "min_failure_rank": min(ranks),
                "avg_failure_rank": sum(ranks) / len(ranks),
                "timestamp": self.fdg.failure_at(int(fault_id))["timestamp"],
                "root_cause": ",".join([self.fdg.gid_to_instance(_) for _ in labels_]),
            }
            for rank_idx, pred in enumerate(preds[:10], start=1):
                detail_row[f"rank_{rank_idx}"] = self.fdg.gid_to_instance(pred)
            detail_rows.append(detail_row)
        detail_df = pd.DataFrame(detail_rows).sort_values(by=["fault_id"])
        detail_df.to_csv(self.config.output_dir / f"test_case_predictions_module_epoch{self.current_epoch}.csv", index=False)
        self.test_case_predictions_df = detail_df
        self._test_step_outputs.clear()
