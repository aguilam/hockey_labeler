import torch
import torch.nn.functional as F


def rink_loss(
    pred: dict[str, torch.Tensor],
    target_heatmap: torch.Tensor,
    target_offset: torch.Tensor,
    target_mask: torch.Tensor,
    w_off: float = 1.0,
) -> dict[str, torch.Tensor]:
    logits = pred["heatmaps"]
    p = torch.sigmoid(logits)
    pos = (target_heatmap == 1).float()
    neg = 1.0 - pos
    neg_w = (1.0 - target_heatmap).pow(4)

    pos_loss = -F.logsigmoid(logits) * (1.0 - p).pow(2) * pos
    neg_loss = -F.logsigmoid(-logits) * p.pow(2) * neg_w * neg
    loss_hm = (pos_loss + neg_loss).sum() / pos.sum().clamp_min(1.0)

    pred_off = pred["offsets"]
    b, c2, h, w = pred_off.shape
    c = c2 // 2

    p_off = pred_off.view(b, c, 2, h, w)
    t_off = target_offset.view(b, c, 2, h, w)
    m = target_mask.view(b, c, 1, h, w).float()

    loss_off = (torch.abs(p_off - t_off) * m).sum() / (m.sum() * 2).clamp_min(1.0)

    loss = loss_hm + w_off * loss_off
    return {"loss": loss, "hm": loss_hm, "off": loss_off}
