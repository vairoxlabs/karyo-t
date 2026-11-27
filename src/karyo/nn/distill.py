"""Output distillation from the CNN detector. The teacher is a trained
karyo.nn.heads.Detector run without gradients; its outputs are constants."""

import torch.nn.functional as F


def output_loss(student_logits, teacher_logits, n):
    """Soft-target binary cross-entropy of the student's heatmap towards the teacher's
    sigmoid heatmap, minus the targets' entropy (so it is the Bernoulli KL divergence, zero
    when the two heatmaps agree). Summed over cells and divided by n, the number of positive
    cells the focal loss divides by, so both are on the same scale. float32."""
    s, t = student_logits.float(), teacher_logits.detach().float()
    p = t.sigmoid()
    kl = p * (F.logsigmoid(t) - F.logsigmoid(s)) + (1 - p) * (F.logsigmoid(-t) - F.logsigmoid(-s))
    return kl.sum() / n
