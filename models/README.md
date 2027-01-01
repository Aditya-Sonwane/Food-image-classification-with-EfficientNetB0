# Model artifacts

- `food101_efficientnetb0_best.keras`: best fine-tuned checkpoint selected by validation accuracy; recommended checkpoint for inference.
- `food101_efficientnetb0_final.keras`: final model saved after fine-tuning.
- `food101_head_best.keras`: best checkpoint from the frozen-backbone classifier-head stage.
- `class_names.json`: ordered output labels. The label order must remain aligned with the model output units.

All model files use the Keras `.keras` format.
