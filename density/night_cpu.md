# CPU density validation queue

Run from repository root with the existing virtual environment.

    .\.venv\Scripts\python.exe -u -m density.night_cpu --smoke
    .\.venv\Scripts\python.exe -u -m density.night_cpu

Smoke uses 24 training and 4 validation shapes. The main run uses 1536 training shapes and all validation shapes with at least 2048 rows. No test evaluation. The output directory is runs/density_night01. The manifest records indices, radii and hashes. A single process lock prevents concurrent writes. After interruption rerun the same command. Completed jobs are skipped and inference resumes from 128-object checkpoints. Feature preparation and gate training restart if gates.pt was not saved. To pause, create an empty STOP file in the output directory, wait for a validation checkpoint and remove STOP before restarting. Keep the machine plugged in and awake.

The summary CSV is replaced after each job. Objects JSON rows contain validation index, category, query count, method, shape IoU and correct points. For geometry jobs these are followed by mean outer radius and correct/total pairs for boundary, interior and small parts. Compare identical query counts. All jobs share the first 256 points. Region masks use the uniform 1024-point reference and 8 nearest other points or <=5% part fraction. Delta and 95% intervals compare to fixed 8/24 within job using 1000 paired object bootstrap samples. Exploratory intervals are unadjusted for multiple comparisons.

Uniform inputs are nested prefixes of 2048 samples. Nonuniform jobs retain 256 uniform queries and draw 768 other points without replacement with median-x split, exponential x gradient or proximity to the first point. Beta scales 8 and 24 independently by (N/1024)^beta. Ball uses training mean radii with bounded counts. Local scales counts by inverse relative 8th-neighbor distance. Geometry adds shrinkage from normal variation. Dilated pools odd ranks 1,3,...,47 and 1,3,...,15 at 2048 points.

Gate jobs train small probability mixers on frozen O42 outputs from 4/12, 8/24 and 16/48. Gate2 uses two neighbor distances, gate3 adds normal variation, gate5 adds prediction margin and entropy. Equal is the unweighted mean. These are pilot ablations inspired by adaptive scales, not DAR-Conv reproductions. Training inputs use the dataset training augmentation. Predictions on training shapes are in-sample for the frozen backbone. Compare gate scores within gate jobs. The full validation split is exploratory and has also been used for checkpoint selection.
