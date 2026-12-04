dirPath = getInfo("image.directory");
imName =  getTitle();
N_rois = roiManager("count");
Image.removeScale;
for (i = 0; i < N_rois; i++) {
	nameRoot = substring(imName, 0, imName.length - 4);
	contourName = nameRoot + "_HandContour-" + (i+1) + ".txt";
	contourPath = dirPath + contourName;
	roiManager("select", i);
	saveAs("XY Coordinates", contourPath);
}
