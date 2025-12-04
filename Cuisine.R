


# libraries
library(tidyverse)
library(tidymodels)
library(jsonlite)
library(tidytext)
library(randomForest)
library(textrecipes)




# read in data
trainSet <- read_file("/Users/eliseclark/Documents/Fall 2025/Stat 348/CuisineComp/train.json") %>%
  fromJSON()

testSet <- read_file("/Users/eliseclark/Documents/Fall 2025/Stat 348/CuisineComp/test.json") %>%
  fromJSON()



# clean up data
trainSet <- trainSet %>%
  unnest(ingredients)

testSet <- testSet %>%
  unnest(ingredients)

trainSet$cuisine <- as.factor(trainSet$cuisine)





## feature engineering 

# list of unique ingredients
ingreds <- trainSet %>%
  distinct(ingredients)

# add column for number of ingredients
trainSet <- trainSet %>% group_by(id, cuisine) %>%
              mutate(n_ingredients = n())
testSet <- testSet %>% group_by(id) %>%
              mutate(n_ingredients = length(ingredients))



trainSet <- trainSet %>%
  group_by(id, cuisine) %>%
  summarize(ingredients = list(as.character(ingredients)), .groups = "drop")

testSet <- testSet %>%
  group_by(id) %>%
  summarize(ingredients = list(as.character(ingredients)), .groups = "drop")



## recipes
cook_recipe <- recipe(cuisine ~ ingredients, data = trainSet) %>%
        step_mutate(ingredients = tokenlist(ingredients)) %>%
        step_tokenfilter(ingredients, max_tokens = 750) %>%
        step_tfidf(ingredients)



## fit model (try svm or xgboost)
cook_mod <- boost_tree(trees = tune(),
                      tree_depth = 7,
                      min_n = 5,
                      learn_rate = tune(),
                      loss_reduction = 0,
                      sample_size = 1) %>%
              set_mode("classification") %>%
              set_engine("xgboost")


## workflow
cook_wf <- workflow() %>%
  add_recipe(cook_recipe) %>%
  add_model(cook_mod)%>%
  fit(data = trainSet)


## predictions
cook_preds <- cook_wf %>%
  predict(new_data = testSet, type = "class")

submission <- tibble(
  id = testSet$id,
  cuisine = cook_preds$.pred_class
)

write.csv(submission, "submission_rf.csv", row.names = FALSE)




# beat 0.72










