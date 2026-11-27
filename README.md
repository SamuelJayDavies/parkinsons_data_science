
Open In Colab
Name: Samuel Davies

Student Number: 2214477

House: Lovelace

Problem: Can voice measurements accurately diagnose Parkinson's Disease
Imports

# Default Packages
import numpy as np                                                                      # The "as" here changes what name the package can be referenced by
import matplotlib.pyplot as plt                                                         # Is used for ploting figures on your screen and acts as the figure GUI manager
import pandas as pd                                                                     # A data structure orientated package that makes dealing with data easy and intuitive
import seaborn as sns                                                                   # Allows for neater data visualisation and multi-dimensional representation
import math                                                                             # Allows for more in-depth performance analysis in discussion of results

# Packages for model implementation                                                                                  
from sklearn.model_selection import train_test_split                                    # Tool used to split the dataset into training and testing paris
from sklearn.tree import DecisionTreeClassifier                                         # Decision Tree Classifier that is used to implement my first model       
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score    # Various imports used for Performance Analysis and Model Evaluation
from sklearn import tree                                                                # Used for the visual representation of the decision tree
from sklearn.linear_model import LogisticRegression                                     # Used to create the Logistic Regression Model 
from sklearn.neural_network import MLPClassifier                                        # Used to create the Multi-Layer Perceptron Model
     
Introduction
Overview of the Problem
The problem/question this notebook is answering is if voice measurements or voice recordings can be used to accurately and consistently diagnose Parkinson's Disease. "Parkinson's disease is a condition in which parts of the brain become progressively damaged over many years". Some of the main symptoms of Parkinson's Disease include:

Involuntary shaking of particular parts of the body
Slow movement
Stiff and inflexible muscles
Parkinson's Disease is a serious medical condition that could benefit from a quick solution such as a diagnostic tool that could accurately diagnose it. This would allow patients to get treatment to reduce the main symptoms and maintain quality of life. This is the tool that could be used in that scenario as voice recordings as an easy tool to use, it could be as simple as when the patient visits the doctor they simply get recorded when speaking.

To solve this problem we will first need to find some data concering the problem question. We will be using a Parkinson's Dataset from the UCI Machine Learning Repository found here: https://archive.ics.uci.edu/ml/datasets/Parkinsons

This dataset is comprised of 195 voice recordings taken from 31 people, 23 with Parkinson's Disease. These voice recordings were captured using Multidimensional Voice Program Analysis (MDVP), an acoustic analysis software used to analyse sound quality using various parameters.

Some early observations to mention regarding the dataset is the slight difference in positive participants for PD out of the 31 people measured. Out of the 31 people, only 8 that were observed were negative for PD. At this time I am not aware if this will be a problem as I need to do some data analysis to look at how many of the 195 voice recordings were taken from individuals with Parkinson's Disease.

To solve this problem I will need to provide a model that can accurately predict the presence and absence of Parkinson's Disease with a high degree of success. A percentage of 80% or higher would suffice as accurate for the data science problem. The models I will be using are models based around classification problems as this is the category this problem lies within.

But before we start looking into potential models, let's first look in detail at the attributes and features that make up our dataset.

Overview of Attributes and Features
Fo(Hz) - Describes the average vocal fundamental frequency. Fundamental Frequency is the vibratory rate of the vocal folds usually between 100 - 150Hz for men and 180Hz to 250Hz for females

Fhi(Hz) - The maximum vocal fundamental frequency reached in the recording

Flo(Hz) - The minimum vocal fundamental frequency reached in the recording

Jitter(%) - Describes the variation in that fundamental frequency

Jitter(Abs) - Same case as above except it is measured as Acoustic backscatter (ABS), which is essentially a different technique/instrument for measuring sound.

RAP - A variation of jitter (RAP): the Relative Average Perturbation, this descibes the average absolute difference between a period and the average of it and its two neighbours, it is then divided by the average period. It is essentially the mean of the period and its two closed periods.

PPQ - A variation of jitter (PPQ) - Period Pertubation Quotient, is the same as RAP but it takes the absolute difference between a period and its four closest neighbours.

DDP - A variation of jitter (DDP): Differences of Differences of Periods, defined as the average absolute difference between the consecutives differences between consecutive intervals, the average of average differences between the periods.

Shimmer - A measure in the variation of amplitude, meaning the change in the relative strength of the sound wave, essentially the volume or loudness.

Shimmer(dB) - Same as above except measured in Decibel Levels, range of values being between 0 - 180 roughly

Shimmer:APQ3 - 3-point Amplitude Pertubation Quotient, same as above except is takes the absolute difference between the amplitude of the period and the average of its neighhours.

Shimmer:APQ5 - 5-point Amplitude Pertubation Quotient, same as above except is takes the absolute difference between the amplitude of the period and the average of its four closest neighbours.

APQ - Amplitude Pertubation Quotient, same as above except is takes hte absolute difference between the amplitude of the period and the average of its ten closest neighhours.

Shimmer:DDA - Difference of Differences of periods, takes the absolute difference between consecutive differences between regular shimmer recordings.

NHR - A measure of the ratio of noise to harmony, it measures the ratio between periodic and non-periodic components of speech/sound.

HNR - A measure of the ratio between harmony and noise, similar to HNR but they are inversely proportional values, but both used to assess the presence of noise in a voice signal.

Target - The health status of the participant: 1 = Parkinson's, 0 - healthy.

RPDE - Nonlinear dynamical complexity measures.

D2 - Nonlinear dynamical complexity measures.

DFA - Signal fractal scailing component.

spread1 - Nonlinear measures of fundamental frequency variation, the spread of the Fo.

spread2 - Nonlinear measures of fundamental frequency variation, the variation of the Fo attribute.

PPE - Nonlinear measures of fundamental frequency variation.

Overview of the Proposed Solution
Overview of Data Description and Exploratory Analysis
Before looking into potential classification models, let's first decide how we plan to get a better understanding of the dataset before creating models. This can help us later understand the limitations of our models and how they reached the conclusions they did.

Initial Insight

I would first perform some descriptive statistics on the dataset to gain an idea as to which attributes/features in particular, could be used during exploratory analysis. This would include, calculating the central tendency or frequency distribution and observing the variability of the data.

Descriptive Visualisation

Once key attributes of interest have been identified, they can then be visualised to allow for easier interpretation. The visualisation used will greatly depend on the type of data, for example frequency distribution would be easier to interpret on a histogram rather than a table.

Exploratory Analysis

After descriptive visualisation has been completed we can then start to look into the dataset attributes and compare them against the target feature. By using scatterplots we will be able to find thresholds for the data which hopefully will be the same thresholds used by our models when they are implemented.

It will also be useful to compare attributes against one another to find which combination of features will separate the positive and negative cases the best.

Overview of how the model will be built
A Classification Problem

Upon closer inspection, it can be seen that this dataset is focused around a classification problem, where the dependent variable is categorical either positive or negative for PD, and our aim is to predict a label for the output variable based on the input variables. For all three models, I will split the data into train and test subsets to allow for the model's performance analysis to be calculated.

The Decision Tree Classifier

For my first model, I am going to be utilising a Decision Tree Classifier. What this will do is it will create a tree-like model of decisions that will attempt to find ranges of values that cause the label assigned to be consistent with its test data. For example, if any fundamental frequency higher than 140Hz for men always results in a positive result, this would represent a leaf of the tree that helps a computer assign the correct diagnosis based on its provided data.

Once I have created the decision tree I will then pass in test data extracted previously to observe its accuracy using a confusion matrix. A confusion matrix essentially shows the number of times I correctly diagnosed a participant and correctly identify negative participants. There are also included metrics to show how frequently I misdiagnosed a participant or incorrectly dismissed them when they had Parkinson's Disease. I will also then output the accuracy score and other performance metrics to gain some insights as to if it is accurate enough for a clinical setting.

The Logistic Regressor

Logistic Regression is derived from Linear Regression and can be used to make far more accurate thresholds for the data than a Linear Regressor. I will first create the Logistic Regressor Classifier and then fit my train data extracted previously. Then, I will make predictions by passing in test data to the newly trained model and evaluate its performance. Evaluation can be done using a confusion matrix and other key performance metrics such as the sensitivity or specificity of the Logistic Regressor.

The Multi-Layer Perceptron Model

An MLP model also has some aspects drawn from linear regression. A single perceptron - a single neuron, is seen like a linear regressor. A multi-layer perceptron is seen as a collection of these perceptrons with hidden layers between the output layer. Implementing an MLP Classifier will be very similar to the logistic regressor. We will first create an MLP Classifier and fit the data like the logistic regressor. Then, pass in our testing data to return the performance metrics of the model, which can be displayed in a confusion matrix. Once all the models are completed, these visualisations will be compared against one another to determine the most effective in answering our question.

Comparisons Between the Models

Once all three models have been created I can then compare the accuracy using the designated modal performance analysers to understand which is more accurate and suitable to solve my original data science problem. An important aspect to also consider is how the models would perform generally. The effectiveness in generalisation won't be explored in this notebook but it can make an impact on the final model that is chosen.

Data Description and Exploratory Analysis
Before being able to analyse the data we first need to import the data. For this I will be using a DataFrame which works well with Tabular data, as each row of our parkinsons.csv file is an observation, and each column a measurement.


parkinsons_data = pd.DataFrame(pd.read_csv("parkinsons.csv"))

# Below I am assigning the attributes column names to make visualisation easier to interpret
parkinsons_data.columns = ['Fo', 'Fhi', 'Flo', 'Jitter(%)', 'Jitter(Abs)', 'RAP', 'PPQ', 
                           'DDP', 'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 
                           'Shimmer:APQ5', 'Shimmer:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'Target', 
                           'RPDE', 'D2', 'DFA', 'spread1', 'spread2', 'PPE']

display(parkinsons_data)
     
Fo	Fhi	Flo	Jitter(%)	Jitter(Abs)	RAP	PPQ	DDP	Shimmer	Shimmer(dB)	...	Shimmer:DDA	NHR	HNR	Target	RPDE	D2	DFA	spread1	spread2	PPE
0	122.400	148.650	113.819	0.00968	0.00008	0.00465	0.00696	0.01394	0.06134	0.626	...	0.09403	0.01929	19.085	1	0.458359	0.819521	-4.075192	0.335590	2.486855	0.368674
1	116.682	131.111	111.555	0.01050	0.00009	0.00544	0.00781	0.01633	0.05233	0.482	...	0.08270	0.01309	20.651	1	0.429895	0.825288	-4.443179	0.311173	2.342259	0.332634
2	116.676	137.871	111.366	0.00997	0.00009	0.00502	0.00698	0.01505	0.05492	0.517	...	0.08771	0.01353	20.644	1	0.434969	0.819235	-4.117501	0.334147	2.405554	0.368975
3	116.014	141.781	110.655	0.01284	0.00011	0.00655	0.00908	0.01966	0.06425	0.584	...	0.10470	0.01767	19.649	1	0.417356	0.823484	-3.747787	0.234513	2.332180	0.410335
4	120.552	131.162	113.787	0.00968	0.00008	0.00463	0.00750	0.01388	0.04701	0.456	...	0.06985	0.01222	21.378	1	0.415564	0.825069	-4.242867	0.299111	2.187560	0.357775
...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...	...
189	174.188	230.978	94.261	0.00459	0.00003	0.00263	0.00259	0.00790	0.04087	0.405	...	0.07008	0.02764	19.517	0	0.448439	0.657899	-6.538586	0.121952	2.657476	0.133050
190	209.516	253.017	89.488	0.00564	0.00003	0.00331	0.00292	0.00994	0.02751	0.263	...	0.04812	0.01810	19.147	0	0.431674	0.683244	-6.195325	0.129303	2.784312	0.168895
191	174.688	240.005	74.287	0.01360	0.00008	0.00624	0.00564	0.01873	0.02308	0.256	...	0.03804	0.10715	17.883	0	0.407567	0.655683	-6.787197	0.158453	2.679772	0.131728
192	198.764	396.961	74.904	0.00740	0.00004	0.00370	0.00390	0.01109	0.02296	0.241	...	0.03794	0.07223	19.020	0	0.451221	0.643956	-6.744577	0.207454	2.138608	0.123306
193	214.289	260.277	77.973	0.00567	0.00003	0.00295	0.00317	0.00885	0.01884	0.190	...	0.03078	0.04398	21.209	0	0.462803	0.664357	-5.724056	0.190667	2.555477	0.148569
194 rows × 23 columns

I will also separate the dependent variable (target) from the feature_frame into its own label_frame.


feature_frame = parkinsons_data.drop(['Target'], axis=1) # Keeping all the features and just removing the outcome variable
label_frame = parkinsons_data[['Target']] # Keeping just the outcome variable
     
With these beginning steps done, we can start looking at some baseline observations of the data.

Descriptive Statistics
I will first take an overall view of the dataset to identify any attributes of key interest for further analysis. This will be done by using pandas .describe() method.


feature_frame.describe()
     
Fo	Fhi	Flo	Jitter(%)	Jitter(Abs)	RAP	PPQ	DDP	Shimmer	Shimmer(dB)	...	Shimmer:APQ	Shimmer:DDA	NHR	HNR	RPDE	D2	DFA	spread1	spread2	PPE
count	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	...	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000	194.000000
mean	154.405119	197.310088	116.537660	0.006212	0.000044	0.003304	0.003436	0.009914	0.029637	0.281510	...	0.024052	0.046897	0.024861	21.890371	0.498967	0.717598	-5.688888	0.226304	2.382240	0.206149
std	41.423535	91.683280	43.531968	0.004859	0.000035	0.002975	0.002762	0.008926	0.018879	0.195106	...	0.016986	0.030509	0.040523	4.436788	0.104035	0.055034	1.091218	0.083572	0.383746	0.090177
min	88.333000	102.145000	65.476000	0.001680	0.000007	0.000680	0.000920	0.002040	0.009540	0.085000	...	0.007190	0.013640	0.000650	8.441000	0.256570	0.574282	-7.964984	0.006274	1.423287	0.044539
25%	117.423000	134.759250	84.768750	0.003460	0.000020	0.001660	0.001860	0.004982	0.016473	0.148250	...	0.013075	0.024668	0.005913	19.197000	0.423579	0.674660	-6.451077	0.173935	2.097181	0.136921
50%	149.239500	176.212000	104.376000	0.004940	0.000030	0.002485	0.002680	0.007455	0.022965	0.219000	...	0.018125	0.038335	0.011635	22.152000	0.496717	0.722169	-5.722462	0.218461	2.363666	0.193985
75%	183.144500	224.317250	140.532750	0.007315	0.000058	0.003853	0.003938	0.011558	0.037650	0.349500	...	0.029272	0.059478	0.025815	25.097250	0.588759	0.761031	-5.081375	0.279512	2.637367	0.252296
max	260.105000	592.030000	239.170000	0.033160	0.000260	0.021440	0.019580	0.064330	0.119080	1.302000	...	0.137780	0.169420	0.314820	33.047000	0.685151	0.825288	-2.434031	0.450493	3.671155	0.527367
8 rows × 22 columns

First attribute that seems surprising is the max value for the Maximum Vocal Frequency (Fhi). I was expecting frequencies around 200 - 250Hz based on my research, but a value of 592Hz seems extremely high. I decided to visualise the frequency distribution for the Fhi value to attempt to understand this anomaly, using pandas .hist() function.


Fhi = feature_frame[["Fhi"]]
Fhi.hist()
     
array([[<Axes: title={'center': 'Fhi'}>]], dtype=object)

Now it can clearly be seen that the high max value mentioned previously is very distant from the rest of the average data, this can be further seen if we increase the bin count of the histogram and show the data as a box and whisker plot.


Fhi.hist(bins=35)
     
array([[<Axes: title={'center': 'Fhi'}>]], dtype=object)


Fhi.boxplot()
     
<Axes: >

This box and whisker plot shows that there are essentially multiple outliers that span a lot further outside of the whiskers limit at roughly 300Hz. This confirms my theory that the max values observed initially were outliers. The fact that 5 of the outliers appear at the same rough frequency leads me to believe that these may have all been from the same participant. It will be interesting to come back to this in the exploratory analysis to view the diagnosis of these outliers.

Another observation I was curious about was the number of recordings that were taken from individuals with Parkinson's and without. From the dataset information we know that only 8 out of the 31 people measured were negative for Parkinson's Disease. This doesn't necessarily mean that the recordings are going to be skewed, as more recordings could have been done on the negative participants than on the positive ones.

I can use my label_frame created earlier and observe the number of entries that were positive or negative.


label_count = label_frame.value_counts()
print(label_count)
     
Target
1         146
0          48
dtype: int64

plt.pie(label_count, labels=["Positive", "Negative"], autopct="%.2f")
     
([<matplotlib.patches.Wedge at 0x7f45f18b3100>,
  <matplotlib.patches.Wedge at 0x7f45f18f85e0>],
 [Text(-0.7840897592575969, 0.7714941668135695, 'Positive'),
  Text(0.7840897231413475, -0.7714942035194595, 'Negative')],
 [Text(-0.42768532323141645, 0.4208150000801288, '75.26'),
  Text(0.427685303531644, -0.42081502010152333, '24.74')])

The pie chart above clearly shows that 3/4 of the observed data was taken from patients with PD. I can understand why as the classification model being used works best when it gains a wide range of recordings with different key attributes. The decision tree works best when it can see lots of different possibilities where PD is possible. With this information, it is more likely to accurately and consistently diagnose it, as it has seen a large range of varying attribute values that guarantee Parkinson's in those cases.

However, this same point can be used against only having 48 recordings for negative patients. This could mean that many individuals that aren't positive for PD, could share unique attribute values that the model assumes based on previous observations, guarantees that they have Parkinson's; when in reality it is due to the lack of negative recordings observed. I can't be sure if this will pose a problem until the model's accuracy is observed.

Shimmer had a similar case to Maximum Vocal Frequency in that the maximum value seemed far larger than the rest of the data as seen below.


shimmer = feature_frame[["Shimmer"]]
shimmer.describe()
     
Shimmer
count	194.000000
mean	0.029637
std	0.018879
min	0.009540
25%	0.016473
50%	0.022965
75%	0.037650
max	0.119080
So I decided to look into this again.


shimmer.hist()
     
array([[<Axes: title={'center': 'Shimmer'}>]], dtype=object)


shimmer.boxplot()
     
<Axes: >

In this case, the boxplot can almost be misleading. At first glance, it looks like it follows the same case as the Fhi attribute. But when looking at the histogram, the correlation changes. There are still outliers in the shimmer data but they are far closer to the range with just a single observation going well above that range. Furthermore, the histogram takes an almost skewed distribution to the right. This is different from Fhi which had a bit more variation. Yet again, if we increase the bin count you can clearly see how that single maximum case is a clear outlier.


shimmer.hist(bins=50)
     
array([[<Axes: title={'center': 'Shimmer'}>]], dtype=object)

This is another case that will be revisited in the exploratory analysis to see if this decline at all correlates with the outcome variable.

Finally, I wanted to look into the variability and distribution of the average vocal fundamental frequency (Fo). This seems like a variable with lots of varitability and seems beneficial to look into further.


Fo = feature_frame[["Fo"]]
Fo.describe()
     
Fo
count	194.000000
mean	154.405119
std	41.423535
min	88.333000
25%	117.423000
50%	149.239500
75%	183.144500
max	260.105000
From this breif overview, I can see that my research was accurate as the figures seem to line up with my sources. The mean landing roughly around 150 makes sense as the total range including male and female participants is 100 - 250, making the median value 125. The standard deviation of 41Hz also makes sense as males can range from 100Hz - 150Hz and females from 180Hz - 250Hz. Finally, the max and min values is slightly higher/lower than the gender counterparts.


Fo.hist()
     
array([[<Axes: title={'center': 'Fo'}>]], dtype=object)

Based on the highest bin ranging between 100 - 125 I believe the majority of participants were male, as these ranges are typically unobtainable for females. This would also further explain the seemingly equal amount of operations between 125 - 200 as this is a brief overlap for male and female participants. It also makes sense for the end of the histogram to have fewer observations at the peak of the female range. It is important to keep in mind that the female fundamental frequency range is larger than males with a 70Hz range compared to a 50Hz range. This could mean that there are more female participants than it would seem at first as they overlap near the middle of the histogram.


Fo.boxplot()
     
<Axes: >

This shows that there are practically zero outliers found in the PD data and that all the values found fall within a reasonable range.

Exploratory Analysis
I saw some interesting obervations in relation to some outliers found in the Maximum Fundamental Frequency and Shimmer attributes. To see if these outliers displayed a key insight, I decided to use a scatter chart to show the relationship between Fhi, Shimmer and Target.


plt.scatter(feature_frame[["Fhi"]], feature_frame[["Shimmer"]], c=label_frame["Target"])
plt.xlabel("Fhi (Hz)")
plt.ylabel("Shimmer")
     
Text(0, 0.5, 'Shimmer')

In the plot above yellow is used to represent a participant positive with Parkinson's Disease, and purple for negative. We can start to see some very interesting behaviour.

The maximum vocal frequency doesn't seem to be very useful as an attribute as we can see a mixture of positive and negative across the whole spectrum. The more interesting property is the shimmer value.

We can see as we go above 0.04 shimmer, every single participant is positive for Parkinson's, including the outliers discovered previously. This is great news for our decision tree classifier as once it also finds this relationship it can become one of the main attributes looked for first to determine if an individual has Parkinson's Disease.

The previous observation found has made me more curious about the other subsets of shimmer properties found during the introduction to the problem, such as RAP, PPQ and DDP. I decided to create a Scatter Plot Matrix (SPloM) including all of the shimmer attributes to see if an even more deterministic attribute could be found.


shimmer_frame = parkinsons_data[['Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 
                           'Shimmer:APQ5', 'Shimmer:APQ', 'Shimmer:DDA', "Target"]]
                           
sns.pairplot(shimmer_frame, hue="Target")
     
<seaborn.axisgrid.PairGrid at 0x7f45f154c3d0>

Here, we are starting to see the same relationship over all the shimmer attributes. They are all skewed to the left with the lower values of shimmer being nondeterministic for diagnosis, but after going over a certain threshold every case is positive for PD.

One of the most interesting observations comes with the comparison between the difference of differences between periods (DDA) and the 3-point amplitude pertubation quotient (APQ3). Here the relationship is directly related as they both increase steadily and consistently. To find the threshold for all positive results I decided to isolate these two attributes to find the value of the last negative result.


plt.scatter(shimmer_frame["Shimmer:DDA"], shimmer_frame["Shimmer:APQ3"], c=shimmer_frame["Target"])
plt.xlabel("Shimmer:DDA")
plt.ylabel("Shimmer:APQ3")
plt.show()
     

With this we can see that around 0.07 is the last seen negative result, meaning that every recording past that was positive for PD. However, there seems to be lots of participants hovering around that figure. So I will take a closer look at that space in particular.


plt.scatter(shimmer_frame["Shimmer:DDA"], shimmer_frame["Shimmer:APQ3"], c=shimmer_frame["Target"])
plt.xlabel("Shimmer:DDA")
plt.ylabel("Shimmer:APQ3")
plt.axis([0.06, 0.08, 0.02, 0.03])
plt.show()
     

It turns out that 0.7 was pretty accurate when we take a closer inspection into the scatter chart. To this end I will create a new dataFrame that contains only results of Shimmer:DDA higher than 0.07 to observe how many participants have been diagnosed.


# For the below line we have to pass the statement into dataframe brackets otherwise it will return
# a series of boolean values instead of individual results, which will cause an ambiguous truth value error
positive_data_frame = shimmer_frame.drop(shimmer_frame[shimmer_frame["Shimmer:DDA"] < 0.07].index)
print(positive_data_frame.count())
     
Shimmer         36
Shimmer(dB)     36
Shimmer:APQ3    36
Shimmer:APQ5    36
Shimmer:APQ     36
Shimmer:DDA     36
Target          36
dtype: int64
We can see this has identified 36 participants out of 195 with Parkinson's Disease. This is likely a decision that will be made as part of my Decision Tree Classifier, as it is proven to result in guarenteed Parkinson's according to my data.

Looking at the Shimmer data provided to be rewarding, so I decided to also look at the Jitter data to see if any similar results could be emulated.


jitter_frame = parkinsons_data[['Jitter(%)', 'Jitter(Abs)', 'RAP', 'PPQ', 
                           'DDP', "Target"]]

sns.pairplot(jitter_frame, hue="Target")                          
     
<seaborn.axisgrid.PairGrid at 0x7f45ed264400>

Here we are starting to see similar comparisons to the Shimmer data. The relationships almost look identical with all the cases of PD coming out near the higher values in frequency. The comparison between DDP and RAP is also very similar to DDA and APQ5. As the relationship looks very similar here to the Shimmer data I decided to create a Scatter Chart comparing Jitter against Shimmer.


shimmer_jitter_frame = parkinsons_data[["Shimmer", "Jitter(%)", "Target"]]
plt.scatter(shimmer_jitter_frame["Shimmer"], shimmer_jitter_frame["Jitter(%)"], c=shimmer_frame["Target"])
plt.xlabel("Shimmer")
plt.ylabel("Jitter(%)")
     
Text(0, 0.5, 'Jitter(%)')

It is clear that an increase in either of these attributes results in Parkinson's Disease. If it wasn't for the two negative cases around 0.04 Shimmer and 0.014 Jitter, it would allow us to create a very wide threshold for lots of the positive cases.

However, this Scatterplot outlines the bigger issue at hand. Lots of the positive and negative cases hover around the lower values of Shimmer/Jitter. Although our previous insight was useful, it isn't enough to create an accurate model and at best would have around 20% accuracy, in specific cases. We need to look at some of the other attributes such as the ratio of noise to harmony (NHR) or some of the dynamic complexity measures such as RPDE or D2.


miscellaneous_features = parkinsons_data[['NHR', 'HNR', 'Target',  
                           'RPDE', 'D2', 'DFA', 'spread1', 'spread2', 'PPE']]

sns.pairplot(miscellaneous_features, hue="Target")    
     
<seaborn.axisgrid.PairGrid at 0x7f45f170d850>

We are starting to see a pattern when looking at all the variables for this dataset and lots of cases of Parkinson's can be quite easily identified as the data progresses. PPE against DFA is the same relationship we have viewed in depth previously. More importantly, we can still see the large overlap of positive and negative cases along the diagonal axis. This is going to cause our Decision Tree Classifier to become far more complicated, as it will require lots of different attributes to be checked before an outcome is reached.

Implementation of the model's
Decision Tree Classifier
As mentioned previously, our problem is a classification problem that lends itself well to a couple of model implementations. One of the simplest of these models is a Decision Tree Classifier. A decision tree acts as a model of decisions and their possible consequences. It starts at the head of the tree and works its way through all the branches until it reaches a leaf, where a decision is made. These branches are based on finding scenarios within the dataset such that every case following that branch has a guaranteed chance of that outcome (based on previous observations). For example, based on our previous observations we can see any participant with a higher shimmer of 0.05 will always have Parkinson's, this would represent a possible branch and leaf in our decision tree.

One of the advantages of this approach is how simple the data is to understand and how the trees can be easily visualised to understand the model's process. Another positive point is that the trees cost in predicting data is logarithmic which will save us time as our data has 23 dimensions.

However, it is common for decision trees to create over-tuned trees that aren't as good with generalisation. This is an especially important point to consider when looking back at the pie chart from the descriptive analysis. It showed that 75% of the data was for positive cases, the model may become hyper-sensitive to diagnose PD more frequently than it should. This will need to be observed going forward.

Before we start creating our Decision Tree Classifier we first need to split our data into training and testing sets. This later allows us to test the performance of the model on unseen data that it has not been trained to recognise. This will be done using sklearn.model_selection's train_test_split() function.


X_train, X_test, y_train, y_test = train_test_split(feature_frame, label_frame, random_state=31, test_size=0.2, shuffle=True)
     
I decided to visualise the test and train sets to ensure they were split correctly.


X_train.count()
     
Fo              155
Fhi             155
Flo             155
Jitter(%)       155
Jitter(Abs)     155
RAP             155
PPQ             155
DDP             155
Shimmer         155
Shimmer(dB)     155
Shimmer:APQ3    155
Shimmer:APQ5    155
Shimmer:APQ     155
Shimmer:DDA     155
NHR             155
HNR             155
RPDE            155
D2              155
DFA             155
spread1         155
spread2         155
PPE             155
dtype: int64

X_test.count()
     
Fo              39
Fhi             39
Flo             39
Jitter(%)       39
Jitter(Abs)     39
RAP             39
PPQ             39
DDP             39
Shimmer         39
Shimmer(dB)     39
Shimmer:APQ3    39
Shimmer:APQ5    39
Shimmer:APQ     39
Shimmer:DDA     39
NHR             39
HNR             39
RPDE            39
D2              39
DFA             39
spread1         39
spread2         39
PPE             39
dtype: int64
Since we have now split our data correctly we can begin to create a Decision Tree Classifier using sklearn.tree.DecisionTreeClassifier. We will then use fit to build the decisiont tree classifier from the training set.


clf = DecisionTreeClassifier()
     
Once we have created our Classifier we now need to fit our train data that was split earlier using .fit() method.


clf = clf.fit(X_train, y_train)
     
To ensure the tree was created sucessfully let's visualise the tree by printing the string returned by the model's export_tree method. It will give us a breif overview of the model's decision process when seeing a new participant passed into its model.


text_representation = tree.export_text(clf, feature_names=list(feature_frame.columns))
print(text_representation)
     
|--- DFA <= -6.65
|   |--- Fo <= 190.57
|   |   |--- HNR <= 25.70
|   |   |   |--- class: 0
|   |   |--- HNR >  25.70
|   |   |   |--- class: 1
|   |--- Fo >  190.57
|   |   |--- spread2 <= 2.72
|   |   |   |--- class: 0
|   |   |--- spread2 >  2.72
|   |   |   |--- class: 1
|--- DFA >  -6.65
|   |--- spread1 <= 0.20
|   |   |--- Fhi <= 219.84
|   |   |   |--- Fo <= 117.99
|   |   |   |   |--- Fo <= 109.04
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- Fo >  109.04
|   |   |   |   |   |--- class: 0
|   |   |   |--- Fo >  117.99
|   |   |   |   |--- class: 1
|   |   |--- Fhi >  219.84
|   |   |   |--- class: 0
|   |--- spread1 >  0.20
|   |   |--- Shimmer:APQ5 <= 0.01
|   |   |   |--- Flo <= 99.85
|   |   |   |   |--- class: 1
|   |   |   |--- Flo >  99.85
|   |   |   |   |--- class: 0
|   |   |--- Shimmer:APQ5 >  0.01
|   |   |   |--- class: 1

We can see for example, if the DFA is less than -6.65 it will stay on the top half of the tree, but if it is larger than -6.65 it will cut to the bottom half of the tree. The order of attributes on the tree are in order of most importance. For example, DFA comes up as the first attribute tested as it is the feature that causes the most split in our target label. This is then followed by Spread1 and Fo, as the second most important features. When that first comparison is completed it is almost like a new set of scatter graphs are created for either path, allowing the next most important feature to be found.

Now that we have seen the decision tree has been made successfully we can perform predictions on the model using test data and the .predict() method.


decision_tree_estimates = clf.predict(X_test)
     
Now that my model has been created and tested, I can use the accuracy score and confusion matrix to evaluate the model's performance. Ideally, we want an accuracy score higher than 80% minimum and our confusion matrix to have no clear bias.


print("Accuracy: ", accuracy_score(y_test, decision_tree_estimates))
     
Accuracy:  0.8461538461538461
An accuracy of 85% fits our requirement. Now that we have seen the accuracy let's look at the confusion matrix of the Decision Tree Classifier Model.


cm_decision_tree = confusion_matrix(y_test, decision_tree_estimates, labels=clf.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_decision_tree, display_labels=clf.classes_)
disp.plot()
     
<sklearn.metrics._plot.confusion_matrix.ConfusionMatrixDisplay at 0x7f45ea16bd60>

Initially ahead of the discussion of results we can already see the model has been very successful with an accuracy of 85% and the confusion matrix shows we have a very accurate specificity, but an issue with our sensitivity. We will touch on this more in our discussion of results.

Logistic Regression
Another method we will be utilising is Logistic Regression which stems from Linear Regression (a method typically used for Regression Problems). Logistic Regression is very similar to linear regression except it is more complex when it comes to the model's line of best fit.

Usual linear regressors will have a straight line that dictates the threshold between the output values, with a logistic regressor we use the sigmoid function to create a more accurate shape of the line. A typical key issue with linear regression is that there is going to be an overlap in observations near the middle and the predictions should be saturating around these values. What passing the linear regressor into a sigmoid transformation does is it allows for a more flexible shape that will be better suited to identifying the correct output label to assign.

Its advantages and disadvantages are similar to the decision tree. It's simple to implement, interpret and very efficient to train. But, similar to the last model does suffer from possible overfitting if the number of observations is too low.

To start we have already split our data in the Decision Tree Classifier model so we will be using the same values for fairness across the models. We will first create a logisticRegression model and fit our train data to it.


# Here I had to increase the maximum number of iterations as the default 100 was causing a convergenceWarning
# I increased the max iterations to solve the problem
log_model = LogisticRegression(random_state = 31, max_iter=400)

# .values will return the values in a mumpy array and .ravel will convert that array shape to the one required by the method .fit()
log_model.fit(X_train, y_train.values.ravel())
     
LogisticRegression(max_iter=400, random_state=31)
In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook.
On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.
Once this is done we can now pass in our test data to observe the model's performance and see how it compares to our decision tree classifier.


log_estimates = log_model.predict(X_test)

print("Accuracy: ", accuracy_score(y_test, log_estimates ))
     
Accuracy:  0.8717948717948718
Already we can see an increase in the model's accuracy up to 87%. Now let's look at the confusion matrix to see if the original issue with sensitivity has been reduced.


cm_log_model = confusion_matrix(y_test, log_estimates , labels=log_model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_log_model, display_labels=log_model.classes_)
disp.plot()
     
<sklearn.metrics._plot.confusion_matrix.ConfusionMatrixDisplay at 0x7f45e846cbb0>

The problem still remains with the incorrect diagnosis but now this current model has 100% accuracy in correctly identifying participants that had Parkinson's. We will look at this in-depth in the discussion.

MLP Regression
To ensure we have the most accurate model we can get, we will also use a Multi-Layer Perceptron to see if we can acquire an even higher accuracy.

An MLP for a regression problem can lead to very big improvements in accuracy and error reduction. For a classification problem, the accuracy will be dependant on the amount of data and since we don't have too many recordings I believe its accuracy won't be much better than the logistic regressor.

A Multi-Layer Perceptron is almost a nest or collection of perceptrons acting as a hidden layer between the input and output layer. This produces very complex behaviour that we will delve deeper into once we have built our first MLP Classifier Model.

MLP models work well with large input data and can also make very accurate predictions with a small amount of data. However, the computation required to implement an MLP model is far longer than the other models shown previously.

The steps to implement an MLP classifier will be very similar to the last two models by first creating the model, then fitting our data and finally passing in our test data.


# Creating the Model
mlp_model = MLPClassifier(max_iter = 1500)

# Fitting the data
mlp_model.fit(X_train, y_train.values.ravel())      

# Passing in our test data, excluded from the train
mlp_estimates = mlp_model.predict(X_test)
     
We can now evaluate the performance with the accuracy score and confusion matrix.


print("Accuracy of the MLP Model : ", accuracy_score(y_test, mlp_estimates))
     
Accuracy of the MLP Model :  0.8461538461538461

cm_MLP = confusion_matrix(y_test, mlp_estimates , labels=mlp_model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_MLP, display_labels=mlp_model.classes_)
disp.plot()
     
<sklearn.metrics._plot.confusion_matrix.ConfusionMatrixDisplay at 0x7f45e794b9d0>

At first it would seem that this model is equal to our decision tree but worse than the Logistic Regressor with an accuracy of 85%. While this is true of this run of the model, it isn't true in all cases.

The Mutli-Layer Perceptron Classifier is Stochastic and incorporates elements of randomness. Stochastic doesn't mean completely random, it means the small specific decisions made by the algorithm can vary on different executions. The learning of the model is still based on historical data, just these small decisions can be random. This can result in an algorithm run on the same data, getting different accuracy scores. In particular, for this model, the run we got gave us 85% but if we created the model again we could get a different accuracy.


# Creating the Model
second_mlp_model = MLPClassifier(max_iter = 1500)

# Fitting the data
second_mlp_model.fit(X_train, y_train.values.ravel())      

# Passing in our test data, excluded from the train
second_mlp_estimates = second_mlp_model.predict(X_test)

print("Accuracy of the second MLP Model : ", accuracy_score(y_test, second_mlp_estimates))
     
Accuracy of the second MLP Model :  0.8717948717948718

cm_second_MLP = confusion_matrix(y_test, second_mlp_estimates , labels=clf.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_second_MLP, display_labels=clf.classes_)
disp.plot()
     
<sklearn.metrics._plot.confusion_matrix.ConfusionMatrixDisplay at 0x7f45e51b07f0>

Now we have got the same accuracy as the Logistic Regressor, just a slightly different distribution in our confusion matrix. It's important to understand this randomness as it doesn't necessarily make Logistic Regression better than MLP, this will be explored in our discussion as the spread of the confusion matrix is important to note.

Discussion of Results
Now that our three models have been completed we can start comparing the performance of the models and which I would ultimately decide on for a clinical setting.

Let's first look at the decision tree.

The Decision Tree Classifier

# Use of .ceil or .floor is dependant on which number it was closer to during the implementation
print("Accuracy of the Decision Tree Model : {0}%".format(math.ceil(accuracy_score(y_test, decision_tree_estimates)*100)))
     
Accuracy of the Decision Tree Model : 85%
Our Decision Tree Classifier achieved an accuracy score of 85%, this was above our requirement of 80% or higher. To get a better understanding of the accuracy let's look at the confusion matrix again.


sns.heatmap(cm_decision_tree, annot=True, cmap="tab10")
plt.title("Confusion Matrix for the Decision Tree Model")
plt.ylabel("Actual label")
plt.xlabel("Predicted Label")
     
Text(0.5, 23.52222222222222, 'Predicted Label')

I'll explain all the parts of a confusion matrix as it is the main performance metric for all our models used in this project.

On the y-axis, we have our actual label that was assigned to the data when it was read into the system. On the x-axis, we have the** predicted label** my model gave the data having no knowledge of its dependent variable.

The top left quadrant represents True Negative (TN), this is where the model predicted correctly that the participant was negative for Parkinson's Disease. The quadrant below that represents the False Negative Rate (FN) otherwise known as Type II errors. Essentially here I had predicted a participant was negative for PD but they were actually positive, in terms of a medical setting this is very harmful by potentially preventing a patient from getting treated as they believe they aren't at risk.

The bottom right quadrant represents True Positive (TP), these are cases where I predicted the participant had PD and they did. This is a particularly important metric as we need to be able to accurately predict real cases of Parkinson's. The top right quadrant represents False Positive (FP), where I predicted they were positive, but they were actually negative. I personally believe in a clinical setting this is less important than the false negative rate as misdiagnosis can be researched further to discover it was a false alarm.

The accuracy of a confusion matrix has already been observed, this tells us how often the model was correct, irrespective of +ve (positive) and -ve (negative). Other metrics include:

Sensitivity: how often the model is correct in +ve, known as True Positive Rate (TPR).
Specificity: how often the model is correct n -ve, known as True Negative Rate (TNR). False Positive Rate is 1 - TNR.
Finally, there is Informedness. Informedness is a metric that is better for both balanced and imbalanced data, and is defined as TPR + TNR - 1. This is especially important for our dataset.

With all that explained let's apply these figures to our Decision Tree Classifier.

Accuracy: 85%
Sensitivity: 93% (28/30)
Specificity: 55% (5/9)
Informedness: 48% (93 + 55 - 100)
When the accuracy was measured during the implementation of our model it seemed that our predictions were very successful, it's only when we start to account for false cases that our model accuracy starts to be called into question. A specificity of 44% is bad and could stem from what I discussed in the descriptive statistics. As we can see from the sensitivity, we can very accurately predict and diagnose PD in cases where they have it, and this could easily have been because the model has been trained on far more observations that were positive than negative (116 positive against only 39 negative). But this is why it's important to look further than just accuracy as a clear problem going forward in this dataset is the lack of observations for negative cases, making the model's negative predictions inaccurate.

I still believe in terms of a medical situation, a false diagnosis is better than a missed case, as upon further research it would be discovered that the conclusion was incorrect. Although we want a model to be accurately balanced, for the case of our question in being able to accurately diagnose Parkinson's from voice recordings; the model above is only slightly incorrect with 2 missed cases out of 30. Let's have a look at the tree model to see if we can understand how these negative cases were missed.


feature_names = ['Fo', 'Fhi', 'Flo', 'Jitter(%)', 'Jitter(Abs)', 'RAP', 'PPQ', 
                           'DDP', 'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 
                           'Shimmer:APQ5', 'Shimmer:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 
                           'RPDE', 'D2', 'DFA', 'spread1', 'spread2', 'PPE']
label_names = ["Positive", "Negative"]

# To make the values a bit more larger to see more clearly
plt.figure(figsize=(12,12))
tree.plot_tree(clf, feature_names = feature_names, class_names = label_names, filled = True)
plt.show()
     

Now, instantly what we can see here are some of the attributes we mentioned in the exploratory analysis. The shimmer and Fhi values can be seen being used as final leaf decisions. The shimmer especially on the left is used to categorise 13 samples and the Fhi 34 samples. These are similar values to the ones we found when looking at the threshold on the scatter plot. The average fundamental frequency (Fo) is also used in lots of decisions and accounts for splitting up 71 samples.

These were all attributes we looked into extensively during our exploratory analysis. We did however miss the DFA component and spread which proved to be very useful metrics for the tree's decision-making. This explains why the specificity of the program was a key issue as this was mentioned when those scatter plots were observed. The higher value thresholds are quite obvious, but at the lower values, there was lots of overlap with the data points. This ultimately proved to be a problem once the model was created.

Ultimately the decision tree proved to give a great insight into the key problems of the dataset while still providing a strong solution to our key problem. However, based on the implementation of my other models, I have a feeling there is one better.

The Logistic Regressor
The second model I created was based on a derived form of Linear Regression called a Logistic Regressor. It was created to solve a key problem with linear regression in that near the middle there isn't a harsh line that splits the values and a more complex shape was required. This is where the Sigmoid function comes in which allows the line to become more of an "S" shape and gives us a very accurate model.

I felt a Logistic Regressor was a good choice for the second model as it is easy to implement, easily interpretable and relatively straightforward to understand. Furthermore, it also doesn't require scaling of features which makes the process simpler. An important point to mention however, was that it didn't necessarily help the overfitting problem we found in the decision tree model and unfortunately suffers from the same problem. But with the dataset we were provided with, this seems like an unavoidable outcome. Now let's look at how the Logistic Regressor performed.

Our Logistic Regressor had a slightly better accuracy of 87% as seen below:


print("Accuracy of the Logistic Regressor : {0}%".format(math.floor(accuracy_score(y_test, log_estimates)*100)))
     
Accuracy of the Logistic Regressor : 87%
So already this model is proving to be slightly more accurate. However, as we saw with the decision tree model we need to look further into the performance metrics before coming to a final conclusion. Let's first have a look at the confusion matrix for this accuracy.


sns.heatmap(cm_log_model, annot=True, cmap="tab10")
plt.title("Confusion Matrix for Logistic Regression Model")
plt.ylabel("Actual label")
plt.xlabel("Predicted Label")
     
Text(0.5, 23.52222222222222, 'Predicted Label')

Interestingly, this increase in accuracy is far more significant than it first seemed. We can now see that we have 100% accuracy in identifying Parkinson's. This is very important to observe over our decision tree classifier as in terms of the problem they were made to address, this model has 100% accuracy in that regard. It is interesting to mention however that there was zero change to the specificity. The True Negative and False Negative values are identical to our previous model which gives us an insight into the dataset and model's limitations.

To get a better understanding let's look at the performance metrics in detail below:

Accuracy: 87%
Sensitivity: 100% (30/30)
Specificity: 44% (4/9)
Informedness: 44% (100 + 44 - 100)
As expected our sensitivity is at 100% with all 30 cases being predicted correctly. At the current time, this makes the Logistic Model my preferred solution of choice as it answers the problem question best with 100% accuracy. This is an increase of 7% over our decision tree model.

Our specificity has not changed from the Decision Tree model still staying at 44%. Alternatively, because our sensitivity has increased it results in our informedness increasing to the same value as the specificity. However, our informedness has lowed more than the decision model, as an error in the negative cases is worth more than the positive cases. This is because only 9 negative cases were observed, making them more valuable for informedness per single case.

In terms of generalisation, neither of these models are great as they are almost specialised to detect or reject Parkinson's Disease, instead of providing an accurate diagnosis for either positive or negative patients. As stated previously this doesn't affect us too much for our problem, but for generalisation it is poor. If this was applied to an equal amount of positive and negative participants I believe the accuracy would be around 70% at best, quite possibly 60% or less. This could be due to overfitting or just due to a lack of training data around negative patients. Either way, it works perfectly fine for our scenario.

The Multi-Layer Perceptron Model
We had previously talked about how to use a Multi-Layer Perceptron for Classification and briefly touched on issues around its Stochastic nature. I will delve into this deeper here while also evaluating the two models we got during our implementation.

Our third and final model was utilising a Multi-Layer Perceptron for Classification. I will evaluate the performance of both implementations and then explain why I believe the Logistic Model to be superior.

Our first implementation of the MLP model gave us an accuracy score of 85%:


print("Accuracy of the MLP Model : {0}%".format(math.ceil(accuracy_score(y_test, mlp_estimates)*100)))
     
Accuracy of the MLP Model : 85%
This is equivalent to our decision tree model and slightly lower than our Logistic Regressor. Also below is the Confusion Matrix for the MLP Model:


sns.heatmap(cm_MLP, annot=True, cmap="tab10")
plt.title("Confusion Matrix for MLP Model")
plt.ylabel("Actual label")
plt.xlabel("Predicted Label")
     
Text(0.5, 23.52222222222222, 'Predicted Label')

This is a more interesting comparison to the other two. We can initially see the positive part of the confusion matrix has improved, while the negative part has worsened. Let's look into the Performance Metrics:

Accuracy: 85%
Sensitivity: 97% (29/30)
Specificity: 44% (4/9)
Informedness: 41% (97 + 44 - 100)
This confusion matrix has ended up in the middle in comparison to the decision tree model. The MLP model has a slightly better sensitivity than the decision tree model but a worse specificity. Interestingly, it has the worst informedness out of all the models implemented as it losses against the Logistic Regressor due to the sensitivity. These factors led me to believe at first, that this was the worst implementation as it was the worst generally and isn't more accurate than my Logistic Model for this particular case. It was only when I did more research and learned about its behaviour that I implemented the model again to find interesting results.

When the model was created for the second time, its accuracy was identical to the Logistic Regressor at 87%:


print("Accuracy of the second MLP Model : {0}%".format(math.floor(accuracy_score(y_test, second_mlp_estimates)*100)))
     
Accuracy of the second MLP Model : 87%
What we will also find is that the confusion matrix is also identical:


sns.heatmap(cm_second_MLP, annot=True, cmap="tab10")
plt.title("Confusion Matrix for Second MLP Model")
plt.ylabel("Actual label")
plt.xlabel("Predicted Label")
     
Text(0.5, 23.52222222222222, 'Predicted Label')

Finally, the performance metrics also show that the models are identical in performance.

Accuracy: 87%
Sensitivity: 100% (30/30)
Specificity: 44% (4/9)
Informedness: 44% (100 + 44 - 100)
Both models have the same TP, FP, FN, and TN values. This is different from the first implementation of the Multi-Layer Perceptron Model which fell in the middle between the Decision tree Classifier and the Logistic Regressor. Both MLP models seem to be quite accurate and could easily replace either the decision tree classifier or the Logistic Regressor.

If I hadn't done further research I would have assumed these models are identical and either is fine. However, after seeing how the accuracy improved on the second MLP implementation I had an idea to look further into how much the accuracy can vary when using an MLP Classifier.

I made a simple loop to run the creation of an MLP model 10 times and observed the variance between each run.


x = 0

for x in range(10):

  test_mlp_model = MLPClassifier(max_iter = 2000)

  test_mlp_model.fit(X_train, y_train.values.ravel())    

  test_mlp_estimate = test_mlp_model.predict(X_test)

  x = x + 1

  print("Accuracy of the MLP Model : {0}%".format(math.floor(accuracy_score(y_test, test_mlp_estimate)*100)))
     
Accuracy of the MLP Model : 87%
Accuracy of the MLP Model : 89%
Accuracy of the MLP Model : 84%
Accuracy of the MLP Model : 66%
Accuracy of the MLP Model : 76%
Accuracy of the MLP Model : 87%
Accuracy of the MLP Model : 87%
Accuracy of the MLP Model : 84%
Accuracy of the MLP Model : 84%
Accuracy of the MLP Model : 76%
Interestingly there is a lot of variance between each run. The mean seems to be around the 70s to 80s. Surprisingly, it reaches 89% on one run which is the highest out all all models tested so far. However, it also reaches 66% the lowest when factoring in previous models.

This was to demonstrate why I believe an MLP model is inferior to the Logistic Regressor. Let's for instance isolate the model with 89% accuracy.


test_mlp_model = MLPClassifier(max_iter = 2000)

test_mlp_model.fit(X_train, y_train.values.ravel())    

test_mlp_estimate = test_mlp_model.predict(X_test)
  
print("Accuracy of the MLP Model : {0}%".format(math.floor(accuracy_score(y_test, test_mlp_estimate)*100)))
     
Accuracy of the MLP Model : 89%

cm_test_MLP = confusion_matrix(y_test, test_mlp_estimate , labels=test_mlp_model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_test_MLP, display_labels=test_mlp_model.classes_)

sns.heatmap(cm_test_MLP, annot=True, cmap="tab10")
plt.title("Confusion Matrix for test MLP Model")
plt.ylabel("Actual label")
plt.xlabel("Predicted Label")
     
Text(0.5, 23.52222222222222, 'Predicted Label')

Now this model seems to have solved our dataset's biggest problem with a specificity of 78% leading to our best informedness score of 71%. This is far better than our other models but strangely it doesn't have 100% sensitivity. I believe the model is able to get such a high specificity due to overfitting of the data. This is a problem where a model gives accurate predictions for training/test data but not for new data. I believe if this model was to receive a newer set of data not part of the training or test datasets it would perform worse than a Logistic Regressor. As the MLP model has been trained too tightly on the training data to provide an accurate score for the initial sample. A model with very high accuracy needs to be questioned as overfitting could be the cause. I felt this was especially true for the 89% accuracy MLP Classifier as it was very accurate in identifying negative cases, a problem that has limited every other model.

This observation has left the Logistic Regressor model as the preferred out of the three methods used. I believe its ability to gain 100% accuracy in positive results and also it's better generalisation when compared to the MLP Model makes it the desired solution to the classification problem.

Conclusion
Our original problem was to determine if voice measurements can accurately diagnose Parkinson's Disease. I believe we were able to answer this question fairly concretely. The final model we decided on was the Logistic Regressor model which had 100% sensitivity to cases involving participants with Parkinson's Disease. I feel this is arguably the most important metric to observe when deciding if the problem question was answered. I can now say that voice measurements can be used to diagnose Parkinson's Disease and furthermore, can be done accurately and consistently using the Logistic Regressor Model.

This is not to say our other models didn't prove to be useful. I was able to make lots of comparisons between my exploratory analysis and the tree model's decision-making. It gave me a good understanding as to why the model wasn't able to predict negative results as accurately as the positive ones. This was followed by discovering one of the key issues with the dataset and its imbalance. The lack of negative participants really affected the accuracy and overall informedness of the models. As mentioned previously, this wasn't a big issue for our project but it really hurt the models when it came to generalisation and data outside of the scope of this task.

The MLP model was also very useful to observe in-depth as it gave me an idea as to how it was able to achieve such a high accuracy score. Although I ended up using the Logistic Regressor model all models could have been used to solve this problem as they had accuracy above 95% in sensitivity which was far beyond 80%, the value initially required.

What would be interesting to look into for the future would be other human features that could be used in tandem with voice recordings to increase its accuracy even further. Potentially there could be the use of biological measurements or even more obscure features like hearing and smell to attempt to find a link between them and voice recordings.

If I were to do this project again I would first try to get a more balanced dataset with the level of positive and negative participants being somewhat equal. Furthermore, I would also try to get a larger dataset as this would allow me to confirm my hypothesis around the generalisation problem with MLPs. If I was able to split the data multiple times, for example, 60-20-20, it would allow me to compare the performance of the models against both testing datasets. This would give me a better insight into how the models would perform generally and would give me a definitive answer to the MLP problem. This is one of the points I felt it didn't fully explore and with more data and time I could have made a big impact on the final model that was chosen.

I feel the problem question was answered and the process planned and implemented provided good results. The Logistic Regressor Model was able to answer our data science problem and ultimately solve our classification problem.

References
Acoustic backscatter profiling sensors (ABS)—Coastal Wiki. (n.d.). Retrieved April 2023, from http://www.coastalwiki.org/wikiAcoustic_backscatter_profiling_sensors_(ABS)

Acoustic measures. (n.d.). Retrieved 9 April 2023, from https://web.nmsu.edu/~lleeper/pages/Voice/simpson/acousticmeasures.html

Bergman, L. D., Rogowitz, B. E., & Treinish, L. A. (1995). A rule-based tool for assisting colormap selection. Proceedings Visualization ’95, 118-125,. https://doi.org/10.1109/VISUAL.1995.480803

Fakultas Kedokteran Universitas Indonesia. (2022). Assessment of Multidimensional Voice Program (MDVP) Parameters in Occupational and Non-occupational Voice Users: A Secondary Data Analysis (Clinical Trial Registration No. NCT05215301). clinicaltrials.gov. https://clinicaltrials.gov/ct2/show/NCT05215301

Fernandes, J., Teixeira, F., Guedes, V., Junior, A., & Teixeira, J. P. (2018). Harmonic to Noise Ratio Measurement—Selection of Window and Length. Procedia Computer Science, 138, 280–285. https://doi.org/10.1016/j.procs.2018.10.040

Parkinson’s disease. (2017, October 23). Nhs.Uk. https://www.nhs.uk/conditions/parkinsons-disease/

PointProcess: Get jitter (ddp)... (n.d.). Retrieved 9 April 2023, from https://www.fon.hum.uva.nl/praat/manual/PointProcess__Get_jitter__ddp____.html

Susana Finger, L., Aparecida Cielo, C., & Schwarz, K. (2009). Acoustic vocal measures in women without voice complaints and with normal larynxes. Brazilian Journal of Otorhinolaryngology, 75(3), 432–440. https://doi.org/10.1016/S1808-8694(15)30663-7

Teixeira, J. P., & Gonçalves, A. (2014). Accuracy of Jitter and Shimmer Measurements. Procedia Technology, 16, 1190–1199. https://doi.org/10.1016/j.protcy.2014.10.134

UCI Machine Learning Repository: Parkinsons Data Set. (n.d.). Retrieved 9 April 2023, from https://archive.ics.uci.edu/ml/datasets/Parkinsons

Understanding Sound—Natural Sounds (U.S. National Park Service). (n.d.). Retrieved 9 April 2023, from https://www.nps.gov/subjects/sound/understandingsound.htm

Voice 2. Jitter. (n.d.). Retrieved 9 April 2023, from https://www.fon.hum.uva.nl/praat/manual/Voice_2__Jitter.html

Voice 3. Shimmer. (n.d.). Retrieved 9 April 2023, from https://www.fon.hum.uva.nl/praat/manual/Voice_3__Shimmer.html

Why Do I Get Different Results Each Time in Machine Learning? - MachineLearningMastery.com. (n.d.). Retrieved 14 April 2023, from https://machinelearningmastery.com/different-results-each-time-in-machine-learning/
