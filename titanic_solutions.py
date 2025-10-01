# Titanic Spark & Hadoop Lab - Solutions (Questions + Code Only)
from pyspark.sql.functions import avg, when, count, col, isnan
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline

# Show schema and first rows
df.printSchema()
df.show(5)

# Select only Name and Fare
df.select('Name', 'Fare').show(5, truncate=False)

# Find the average Age and Fare
df.select(avg('Age').alias('avg_age'), avg('Fare').alias('avg_fare')).show()

# Filter passengers older than 28
df.filter(df.Age > 28).show(5)

# Count distinct values in the Name column
df.select('Name').distinct().count()

# Group by Name and find average Fare
df.groupBy('Name').agg(avg('Fare').alias('avg_fare')).show(5)

# Group by Pclass and compute survival rate
df.groupBy('Pclass').agg(avg('Survived').alias('survival_rate')).show()

# Group by Sex and compute survival rate
df.groupBy('Sex').agg(avg('Survived').alias('survival_rate')).show()

# Check missing values per column
df.select([count(when(col(c).isNull() | isnan(c) | (col(c) == ''), c)).alias(c) for c in df.columns]).show()

# Fill missing values (Age median, Cabin Unknown, Embarked U)
median_age = df.approxQuantile('Age', [0.5], 0.01)[0]
df_clean = df.fillna({'Age': median_age, 'Cabin': 'Unknown', 'Embarked': 'U'})

# Train Logistic Regression model
sex_indexer = StringIndexer(inputCol='Sex', outputCol='SexIndexed')
embarked_indexer = StringIndexer(inputCol='Embarked', outputCol='EmbarkedIndexed')
assembler = VectorAssembler(inputCols=['Pclass','Age','SibSp','Parch','Fare','SexIndexed','EmbarkedIndexed'], outputCol='features')
lr = LogisticRegression(featuresCol='features', labelCol='Survived')
pipeline = Pipeline(stages=[sex_indexer, embarked_indexer, assembler, lr])
train, test = df_clean.randomSplit([0.7, 0.3], seed=42)
model = pipeline.fit(train)
preds = model.transform(test)
preds.select('PassengerId','Survived','prediction').show(10)
