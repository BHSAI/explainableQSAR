# Development and evaluation of explainable QSAR models to predict respiratory irritation

Chemical-induced respiratory irritation is a critical human health concern because of its potential to cause both acute and chronic injuries. Therefore, assessing the respiratory irritation potential of chemicals is crucial for protecting human health. Due to limited human data, human risk assessment often relies on extrapolating animal data, which can be imprecise and resource intensive. New approach methodologies are being developed to reduce the reliance on animal testing and streamline chemical risk assessment methods. We developed a computational workflow to integrate explainable artificial intelligence (XAI) approaches into the QSAR modeling pipeline to predict chemical-induced respiratory irritation.

We developed and assessed multiple QSAR models by combining different machine learning algorithms and diverse molecular representations. The models achieved an average cross-validated AUROC of 0.88, accuracy of 0.81, and Matthews correlation coefficient of 0.62, with external test set evaluation indicating good generalizability. We applied one widely used XAI method, i.e., Shapley additive explanations (SHAP), to explain the predictions of our QSAR models. By providing both global and local explanations of model predictions, the SHAP analyses revealed the inner working of our respiratory irritation models and prioritized the key molecular descriptors and fingerprints (e.g., BCUT descriptors) contributing most to the prediction of respiratory irritation.

The explainable models developed in this work will be very useful in risk assessment and early stage of drug discovery for predicting chemical-induced respiratory irritation.

## Install explainableQSAR-Respiratory_irritation
explainableQSAR-Respiratory_irritaiton supports Python 3.12. All other systems are experimental. 

### Create virtual environment

#### 1. Create a virtual env with Python 3.12
Go to the directory where the new environment directory be installed in. Define an environment variable - "ENVROOT".

```bash
export ENVROOT=~ # or the directory as your environment root
```

> *We use "explainableQSAR-env" as an example here.*

```bash
# BHSAI only: 
# module load python/3.12
python3.12 -m venv explainableQSAR-env
```

#### 2. Activate the environment
```bash
source $ENVROOT/explainableQSAR-env/bin/activate
```

#### 3. Clone explainableQSAR repository
```bash
git clone https://github.com/BHSAI/explainableQSAR.git
```

#### 4. Install pip requirements
```bash
cd explainableQSAR/Respiratory_irritation
pip install -r requirements.txt
```

#### 5. Create jupyter notebook kernel
To run explainableQSAR from Jupyter Notebook, run the following command for creating a new kernel,  :
```bash
python -m ipykernel install --user --name explainableQSAR-env
```

## A collection of explainableQSAR notebooks
- [Data preprocessing and splitting](./data_preprocessing_split)
- [Model training](./training)
- [Model testing](./test)
