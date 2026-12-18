"""Profile training steps and export a Chrome trace for a configured model."""

from torch.profiler import profile, ProfilerActivity
import torch

from src.models.SCNN import SCNN
from src.transform.tranformators import apply_image_transform, apply_image_transform_noscramble
from src.data.data_loading import HFDataloader
from src.config.training_config import TrainingConfig 
import os


def profile_model(model, dataloader, criterion, optimizer):
    """Warm up a model, profile ten training steps, and save the trace to disk."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_iter = iter(dataloader)

    # warmup — let compile finish (usually 2–5 iterations)
    for batch in range(10):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(dataloader)
            batch = next(train_iter)
        
        model.train()
        inputs, labels = batch["data"], batch["labels"]
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)
        batch_total = labels.size(0)
        batch_correct = (predicted == labels).sum().item()
    
    # Record only the measured iterations, after warming up the model.
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True) as prof:

        for _ in range(10):  # Profile a few steps
            
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(dataloader)
                batch = next(train_iter)
            
            model.train()
            inputs, labels = batch["data"], batch["labels"]
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            batch_total = labels.size(0)
            batch_correct = (predicted == labels).sum().item()

    # Analyze the results
    print(prof.key_averages().table(sort_by="cuda_time_total",row_limit=10))

    # Export for detailed analysis
    model_name = model.__class__.__name__
    # ensure the output directory exists
    os.makedirs("/project_antwerp/MD_DL_DPP8-9/output/profiling", exist_ok=True)
    filepath = f"/project_antwerp/MD_DL_DPP8-9/output/profiling/{model_name}_trace.json"
    prof.export_chrome_trace(filepath)
    print(f"Trace exported to {filepath}")


if __name__ == "__main__":
    # load dotenv variables for HuggingFace API token
    from dotenv import load_dotenv
    load_dotenv()
    
    config = TrainingConfig(
        model_class=SCNN,
        model_args={
            "input_size": 168,
            "dropout_rate": 0.2
        },
        batch_size=128,
    )
    torch.set_float32_matmul_precision('high')
    # Initialize model
    model = config.model_class(**config.model_args)
    model = torch.compile(model)
    dataloader = HFDataloader.initialize_dataloaders(config)["train"]
    criterion = config.criterion()
    optimizer = config.optimizer(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    # Get a batch of data
    prof = profile_model(model, dataloader, criterion, optimizer)
    

    