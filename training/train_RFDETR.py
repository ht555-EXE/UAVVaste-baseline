from rfdetr import RFDETRLarge
from torch import device

def main():
    model = RFDETRLarge()

    model.train(dataset_dir="./rfdetr_masks",
                epochs=300, 
                batch_size=4,
                grad_accum_steps=4, 
                device="mps",
                early_stopping=True,
                early_stopping_patience=50,
                output_dir="./rfdetr_output")

if __name__ == "__main__":
    main()