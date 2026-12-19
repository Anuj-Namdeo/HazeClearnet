import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    path
):

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)

    print(f"Checkpoint saved: {path}")