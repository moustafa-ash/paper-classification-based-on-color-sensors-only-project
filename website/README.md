# Paper Classifier

A local website for the existing NodeMCU ESP-32S scanner. It uses the project's saved Random Forest pipeline, including its fitted preprocessing, to classify red, green, blue, and clear frequencies. The five possible results are black matte paper, cardboard, colored craft paper, glossy paper, and white printing paper.

## Start the website

Extract the ZIP, open a terminal in the `paper-classifier` folder, and run this command with Python 3.10 or newer.

```powershell
python server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in desktop Chrome or Edge. Keep the server terminal open. You can use **Try a sample** to classify a recorded development scan without plugging in the scanner. This uses the same prediction endpoint as a live scan.

## Scan a sheet

1. Plug the ESP32 into the computer using a USB data cable. If the board still needs the project's firmware, upload `arduino/paper_classifier/paper_classifier.ino` from the original project ZIP.
2. Close Arduino Serial Monitor and any data logger using the same port.
3. Click **Connect scanner** and select the board's serial port.
4. Insert or position the paper at the sensor, then press the hardware **SCAN** button. The prediction and four readings appear on the page.

Keep the sheet position, lighting, and sensor distance consistent with the training setup. The displayed result is a prediction for one scan. The comparison samples were drawn from development data and are for exercising the website.

## Integration

The browser reads the existing firmware at 115200 baud. It handles `SCAN_BEGIN`, `SCAN,red,green,blue,clear`, and `ERROR` messages. It sends the readings to the local Python server as JSON using the four channel names with the `_hz` suffix. Recent results are held in the current browser page.

The bundled model contains the fitted scaler and all 200 trees exported from `jana_selected_pipeline.joblib`. The server applies the pipeline's feature formulas, scaling, float32 conversion, and tree averaging using standard Python. The model was exported without retraining. To reproduce the export, install NumPy 2.5.5 and joblib 1.6.0 in a separate developer environment and run `python export_model.py PATH_TO_ORIGINAL_JOBLIB`. The export tool checks the hash of the original release.


## Live scanner integration check

On December 18, 2026, Chrome's prediction history showed successful USB scanner responses. The operator identified the following physical samples:

| Actual paper | Observed prediction | Result |
| --- | --- | --- |
| Black matte | Black matte | Correct (serial-to-API check) |
| White printing | White printing | Correct (Chrome USB) |
| Colored craft | Black matte on at least one scan | Misclassified (Chrome USB) |
| Glossy | Colored craft | Misclassified (Chrome USB) |
| Cardboard | Sample unavailable | Pending |

These demonstration observations establish connectivity and illustrate classification errors. The operator confirmed the sample labels, and the browser showed successful predictions. The scans are outside the recorded independent evaluation, which remains the basis for the reported research metrics.
