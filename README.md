<h2>TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-Ultrasound-Three-Classes (2026/08/23)</h2>

This is the first experiment of Image Segmentation for <b>Breast Cancer Ultrasound Three Classes: Benign, Malignant and 
Lobular Carcinoma In Situ (LCIS) </b>
 based on
our <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">TensorFlowFlexUNet Model</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>) and a 512x512 pixels PNG 
 <a href="https://drive.google.com/file/d/1T1H4-qnENWcaA11Jg7Xdx9bM75oCxZBG/view?usp=sharing">
Augmented-Breast-Cancer-Three-Classes-ImageMask-Dataset.zip</a> with colorized masks, which was derived by us from 
<br><br>
<a href="https://www.kaggle.com/datasets/ajithdari/breastmask-3-benign-malignant-and-lcis-dataset">
<b>BreastMask-3: Benign, Malignant & LCIS Dataset
</b>
</a>.by Mukesh Dilip.
<br><br>
<hr>
<b>Actual Image Segmentation for Breast Cancer Ultrasound Three Classes Images of 512x512 pixels</b><br>
As shown below, the inferred masks resemble the ground-truth masks. <br>
<br>
<b>class-color-map = {Benign: green, LCIS: blue, Malignant: red}</b><br>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/Benign_10056.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/Benign_10056.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/Benign_10056.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_8_LCIS_10016.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_8_LCIS_10016.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_8_LCIS_10016.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_8_Malignant_10117.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_8_Malignant_10117.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_8_Malignant_10117.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was derived from the following Kaggle website:<br><br>
<a href="https://www.kaggle.com/datasets/ajithdari/breastmask-3-benign-malignant-and-lcis-dataset">
<b>BreastMask-3: Benign, Malignant & LCIS Dataset
</b>
</a> <br>
<b>Multi-class breast cancer images with precise segmentation masks.</b> 
<br>.by Mukesh Dilip.
<br><br>
The following explanation was taken from the website above.
<br><br>
<b>About Dataset</b><br>
<b>Context</b><br>
Breast cancer remains one of the most common and life-threatening diseases worldwide. Early detection and precise 
localization of abnormal tissue regions are critical for improving diagnosis and treatment outcomes. 
Recent advances in deep learning have significantly enhanced automated analysis of medical images, 
particularly in classification and segmentation tasks.
<br><br>
To support research in this domain, this dataset provides a collection of annotated breast histopathology 
images categorized into three clinically relevant classes: Benign, Malignant, and Lobular Carcinoma In Situ (LCIS), 
along with corresponding segmentation masks.
<br><br>
<b>Content</b><br>
The dataset consists of:<br><br>
<b>Image Data</b><br>
High-resolution breast histopathology images.Organized into three classes:<br>
<ul>
<li>Benign</li>
<li>Malignant</li>
<li>LCIS</li>
</ul>
<b>Segmentation Masks</b><br>
<ul>
<li>Pixel-wise ground truth masks for each image</li>
<li>Highlight regions of interest (tumor/lesion areas)</li>
<li>Suitable for supervised segmentation tasks</li>
</ul>
<br>
<b>License</b><br>
Unknown
<br>
<br>
<h3>
2 Breast Cancer Ultrasound ImageMask Dataset
</h3>
<h3>2.1 Download ImageMask Dataset</h3>
 If you would like to train this Breast-Ultrasound-Images Segmentation model yourself,
 please download the dataset from Google Drive  
 <a href="https://drive.google.com/file/d/1T1H4-qnENWcaA11Jg7Xdx9bM75oCxZBG/view?usp=sharing">
Augmented-Breast-Cancer-Three-Classes-ImageMask-Dataset.zip</a> 
Expand the downloaded ImageMaskDataset and put it under <b>./dataset</b> folder to be
<br>
<pre>
./dataset
└─Breast-Cancer-Three-Classes
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
         ├─images
         └─masks
</pre>
<br>
<b>Breast-Cancer-Three-Classes Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/Breast-Cancer-Three-Classes_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for the
 training set of our segmentation model.
<br>
<br>
<h3>2.2 Derivation of ImageMask Dataset</h3>
<b>Step 1</b><br>
We generated a 512x512-pixels PNG ImageMask Dataset with colorized masks 
(Benign: green, LCIS: blue, and Malignant: red) from the original dataset.<br><br>
<b>Step 2</b><br>
To address the limited size of the original dataset, we generated our own 
<a href="https://drive.google.com/file/d/1T1H4-qnENWcaA11Jg7Xdx9bM75oCxZBG/view?usp=sharing">Augmented-Breast-Cancer-Three-Classes-ImageMask-Dataset</a> from the ImageMask Dataset
by using the following offline augmentation tools.<br>
<a href="https://github.com/sarah-antillia/Image-Deformation-Tool">Image-Deformation-Tool</a><br>
<a href="https://github.com/sarah-antillia/Image-Distortion-Tool">Image-Distortion-Tool</a>
<br><br>
<h3>2.3 Train Sample Images and Masks</h3>
<b>Train_sample_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_sample_masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/train_masks_sample.png" width="1024" height="auto">
<br>

<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained Breast-Ultrasound-Images TensorFlowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Breast-Ultrasound-Images and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters=16 </b> and large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large <b>num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
generator     =  False
image_width    = 512
image_height   = 512
image_channels = 3
num_classes    = 4
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.04
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with the patience parameter.
<pre>
[train]
patience      = 10
</pre>

<b>RGB Color map</b><br>
Specifed rgb color map dict for Breast-Ultrasound-Images 3 classes.<br>
<pre>
[mask]
mask_datatype= "categorized"
mask_file_format = ".png"
;Breast-Cancer-Three-Classes rgb color map dict for 1+3 classes.
;        background:black, Benign:green, LCIS:blue, Malignant: red
rgb_map = {(0,0,0):0,(0,255,0):1, (0,0,255):2, (255,0,0):3}
</pre>

<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>

By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in the <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
As shown below, early in the model training, the predicted masks from our UNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br> 
<br>
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 23,24,25)</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>

<b>Epoch_change_inference output at ending (epoch 48,49,50)</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>

In this experiment, the training process was terminated at epoch 50.<br><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/train_console_output_at_epoch50.png" width="1024" height="auto"><br>
<br>

<a href="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/eval/train_losses.png" width="520" height="auto"><br>

<br>

<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Breast-Ultrasound-Images</b> folder,<br>
and run the following bat file to evaluate the TensorFlowUNet model for Breast-Ultrasound-Images.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer_aug.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/evaluate_console_output_at_epoch50.png" width="1024" height="auto">
<br><br>Image-Segmentation-Breast-Ultrasound-Images

<a href="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this Breast-Ultrasound-Images/test was not low, and dice_coef_multiclass 
not high, as shown below.
<br>
<pre>
categorical_crossentropy,0.0303
dice_coef_multiclass,0.9843
</pre>
<br>

<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Breast-Ultrasound-Images</b> folder<br>
,and run the following bat file to infer segmentation regions for images using the Trained-TensorFlowUNet model for Breast-Ultrasound-Images.<br>
<pre>
./3.infer.bat
</pre>
This simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer_aug.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/mini_test_masks.png" width="1024" height="auto"><br>

<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for Breast Cancer Ultrasound Three Classes of 512x512 pixels</b><br>
As shown below, the inferred masks look similar to the ground truth masks except for the second and sixth cases.<br>
<br>
<b>class-color-map = {Benign: green, LCIS: blue, Malignant: red}</b><br>
<br>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/Benign_10406.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/Benign_10406.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/Benign_10406.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_7_Benign_10367.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_7_Benign_10367.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_7_Benign_10367.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_8_LCIS_10035.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_8_LCIS_10035.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_8_LCIS_10035.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_8_LCIS_10043.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_8_LCIS_10043.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_8_LCIS_10043.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_7_Malignant_10082.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_7_Malignant_10082.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_7_Malignant_10082.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/images/deformed_alpha_1300_sigmoid_7_Malignant_10138.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test/masks/deformed_alpha_1300_sigmoid_7_Malignant_10138.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Breast-Cancer-Three-Classes/mini_test_output/deformed_alpha_1300_sigmoid_7_Malignant_10138.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. Breast lesion detection using an anchor-free network from ultrasound images with segmentation-based enhancement</b><br>
Yu Wang & Yudong Yao<br>
<a href="https://www.nature.com/articles/s41598-022-18747-y">
https://www.nature.com/articles/s41598-022-18747-y
</a>
<br>
<br>
<b>2. Classification of Breast Cancer Ultrasound Images with Deep Learning-Based Models </b><br>
Fatih Uysa,and Mehmet Murat Köse<br>
<a href="https://www.mdpi.com/2673-4591/31/1/8/html">
https://www.mdpi.com/2673-4591/31/1/8/html
</a>
<br>
<br>
<b>3. A CNN Deep Learning Technique for Prediction of Breast Cancer using Ultrasound Image
</b><br>
Atisham Khan and Silky Pareyani<br>
<a href="https://www.jetir.org/papers/JETIR2303813.pdf">
https://www.jetir.org/papers/JETIR2303813.pdf
</a>
<br>
<br>
<b>4. Discrimination of Breast Cancer Based on Ultrasound Images and Convolutional Neural Network
</b><br>
Rui Du,Yanwei Chen,Tao Li, Liang Shi,Zhengdong Fei,and Yuefeng Li
<br>
<a href="https://www.hindawi.com/journals/jo/2022/7733583/">
https://www.hindawi.com/journals/jo/2022/7733583/
</a>
<br>
<br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-BUS-BRA</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUS-BRA">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUS-BRA</a>
<br>
<br>
<b>6. TensorFlow-FlexUNet-Image-Segmentation-BUS-UC</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUS-UC">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUS-UC</a>
<br>
<br>
<b>7. TensorFlow-FlexUNet-Image-Segmentation-BUS-UCLM</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUS-UCLM">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUS-UCLM
</a>
<br><br>
<b>8. TensorFlow-FlexUNet-Image-Segmentation-BUSI-WHU-Breast-Cancer</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUSI-WHU-Breast-Cancer">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BUSI-WHU-Breast-Cancer
</a>
<br><br>
