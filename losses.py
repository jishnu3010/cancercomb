import torch
import torch.nn as nn
from typing import Optional, Tuple

class CancerComboLoss(nn.Module):
    """Composite loss module combining Mean Squared Error over dose viability matrices
    and pairwise Margin Ranking Loss (for Spearman rank correlation optimization).
    """
    
    def __init__(
        self,
        rank_lambda: float = 1.0,
        num_ranking_pairs: int = 256,
        ranking_seed: Optional[int] = None,
    ):
        super().__init__()
        self.mse = nn.MSELoss()
        self.rank_lambda = rank_lambda
        self.num_ranking_pairs = num_ranking_pairs
        self.ranking_seed = ranking_seed
        self._ranking_generator: Optional[torch.Generator] = None
        self._ranking_generator_device: Optional[torch.device] = None

    def _get_ranking_generator(self, device: torch.device) -> Optional[torch.Generator]:
        if self.ranking_seed is None:
            return None
        if self._ranking_generator is None or self._ranking_generator_device != device:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(self.ranking_seed))
            self._ranking_generator = gen
            self._ranking_generator_device = device
        return self._ranking_generator
        
    def _get_ranking_pairs(self, num_points: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select dose-coordinate pairs: stochastic in training, exhaustive deterministic in eval."""
        if self.training:
            gen = self._get_ranking_generator(device)
            # Sample pairs of indices using isolated ranking RNG when configured
            idx1 = torch.randint(0, num_points, (self.num_ranking_pairs,), device=device, generator=gen)
            idx2 = torch.randint(0, num_points, (self.num_ranking_pairs,), device=device, generator=gen)

            # Avoid self-pairs
            mask = idx1 != idx2
            return idx1[mask], idx2[mask]

        # Deterministic exhaustive ordered non-self pairs: N * (N - 1) pairs, no RNG used
        i_grid, j_grid = torch.meshgrid(
            torch.arange(num_points, device=device),
            torch.arange(num_points, device=device),
            indexing="ij",
        )
        off_diag = i_grid != j_grid
        return i_grid[off_diag], j_grid[off_diag]

    def _compute_ranking_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Computes pairwise margin ranking loss across flattened dose grid points."""
        B = y_pred.size(0)
        pred_flat = y_pred.view(B, -1)
        true_flat = y_true.view(B, -1)
        N = pred_flat.size(1)

        if N < 2:
            return torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)

        idx1, idx2 = self._get_ranking_pairs(N, y_pred.device)

        if len(idx1) == 0:
            return torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)

        pred1 = pred_flat[:, idx1]  # (B, P)
        pred2 = pred_flat[:, idx2]  # (B, P)
        true1 = true_flat[:, idx1]  # (B, P)
        true2 = true_flat[:, idx2]  # (B, P)

        target_sign = torch.sign(true1 - true2)  # +1 if true1 > true2, -1 if true1 < true2
        valid_mask = (target_sign != 0).float()

        if not valid_mask.any():
            return torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)

        # Mathematically equivalent pairwise margin ranking loss using a dense multiplier mask.
        # This keeps shapes static/known and avoids the dynamic CUDA masked_select reduction deadlock.
        loss_pairs = torch.clamp(-target_sign * (pred1 - pred2), min=0.0)
        num_valid = valid_mask.sum().clamp(min=1.0)
        return (loss_pairs * valid_mask).sum() / num_valid

    def compute_components(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (total_loss, mse_loss, ranking_loss) without altering the composite formula."""
        loss_mse = self.mse(y_pred, y_true)
        loss_rank = self._compute_ranking_loss(y_pred, y_true)
        loss_total = loss_mse + self.rank_lambda * loss_rank
        return loss_total, loss_mse, loss_rank

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the composite loss: Surface MSE + λ_rank * Ranking Loss.

        Args:
            y_pred: Predicted viability of shape (B, M, N).
            y_true: Ground truth viability of shape (B, M, N).

        Returns:
            torch.Tensor: Scalar combined loss value.
        """
        loss_total, _, _ = self.compute_components(y_pred, y_true)
        return loss_total

