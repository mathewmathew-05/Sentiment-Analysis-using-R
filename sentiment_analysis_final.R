# ============================================
# IMDB SENTIMENT ANALYSIS — FULL PIPELINE
# ============================================

# STEP 1: LOAD ALL LIBRARIES
library(readr)
library(dplyr)
library(ggplot2)
library(stringr)
library(tidytext)
library(wordcloud)
library(wordcloud2)
library(RColorBrewer)
library(scales)
library(tm)
library(SnowballC)
library(textstem)
library(textclean)
library(text2vec)
library(Matrix)
library(quanteda)
library(quanteda.textmodels)
library(caret)
library(pROC)
library(reshape2)

# ============================================
# STEP 2: LOAD DATA
# ============================================
df <- read_csv("IMDB Dataset.csv")
dim(df)
head(df)
colnames(df)
table(df$sentiment)

# ============================================
# STEP 3: EDA
# ============================================
sum(is.na(df))
sum(duplicated(df$review))
df <- df[!duplicated(df$review), ]
dim(df)
prop.table(table(df$sentiment)) * 100

# Sentiment distribution plot
ggplot(df, aes(x = sentiment, fill = sentiment)) +
  geom_bar() +
  geom_text(stat = "count", aes(label = ..count..),
            vjust = -0.5, size = 5) +
  scale_fill_manual(values = c("negative" = "#FF6B6B",
                               "positive" = "#51CF66")) +
  labs(title = "Distribution of Sentiments in IMDB Reviews",
       subtitle = "Checking if dataset is balanced",
       x = "Sentiment", y = "Number of Reviews") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

# Review length analysis
df$review_length <- nchar(df$review)
df$word_count <- str_count(df$review, "\\S+")
summary(df$review_length)
summary(df$word_count)

ggplot(df, aes(x = review_length, fill = sentiment)) +
  geom_histogram(bins = 50, alpha = 0.7, position = "identity") +
  scale_fill_manual(values = c("negative" = "#FF6B6B",
                               "positive" = "#51CF66")) +
  labs(title = "Distribution of Review Lengths",
       subtitle = "Do positive and negative reviews differ in length?",
       x = "Review Length (characters)", y = "Count") +
  theme_minimal(base_size = 13)

ggplot(df, aes(x = sentiment, y = word_count, fill = sentiment)) +
  geom_boxplot(alpha = 0.7) +
  scale_fill_manual(values = c("negative" = "#FF6B6B",
                               "positive" = "#51CF66")) +
  labs(title = "Word Count by Sentiment",
       subtitle = "Are longer reviews more positive or negative?",
       x = "Sentiment", y = "Word Count") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

# Top words before cleaning
data("stop_words")  # ← FIX 3: load here before using
words_df <- df %>% unnest_tokens(word, review)
words_df %>%
  count(word, sort = TRUE) %>%
  head(20) %>%
  ggplot(aes(x = reorder(word, n), y = n)) +
  geom_col(fill = "#4DABF7") +
  coord_flip() +
  labs(title = "Top 20 Most Common Words (Before Cleaning)",
       subtitle = "Notice how useless words dominate",
       x = "Word", y = "Count") +
  theme_minimal(base_size = 13)

# FIX 1: Define positive and negative reviews BEFORE word clouds
positive_reviews <- df %>% filter(sentiment == "positive")
negative_reviews <- df %>% filter(sentiment == "negative")

# Word clouds
pos_words <- positive_reviews %>%
  mutate(review = str_replace_all(review, "<.*?>", " ")) %>%
  unnest_tokens(word, review) %>%
  anti_join(stop_words, by = "word") %>%
  filter(!word %in% c("br", "film", "movie", "movies")) %>%
  filter(nchar(word) > 2) %>%
  count(word, sort = TRUE) %>%
  head(100)

neg_words <- negative_reviews %>%
  mutate(review = str_replace_all(review, "<.*?>", " ")) %>%
  unnest_tokens(word, review) %>%
  anti_join(stop_words, by = "word") %>%
  filter(!word %in% c("br", "film", "movie", "movies")) %>%
  filter(nchar(word) > 2) %>%
  count(word, sort = TRUE) %>%
  head(100)

# FIX 4: Safe dev.off()
if (!is.null(dev.list())) dev.off()
par(mar = c(0,0,2,0))
set.seed(42)
wordcloud(words = pos_words$word, freq = pos_words$n,
          min.freq = 10, max.words = 80,
          colors = brewer.pal(9, "Greens"),
          random.order = FALSE, rot.per = 0.2,
          scale = c(3, 0.4))
title("Positive Reviews", cex.main = 1.2)

if (!is.null(dev.list())) dev.off()
par(mar = c(0,0,2,0))
set.seed(42)
wordcloud(words = neg_words$word, freq = neg_words$n,
          min.freq = 10, max.words = 80,
          colors = brewer.pal(9, "Reds"),
          random.order = FALSE, rot.per = 0.2,
          scale = c(3, 0.4))
title("Negative Reviews", cex.main = 1.2)

# ============================================
# STEP 4: PREPROCESSING
# ============================================
df$sentiment <- ifelse(df$sentiment == "positive", 1, 0)
table(df$sentiment)

clean_text <- function(text) {
  text <- str_replace_all(text, "<.*?>", " ")
  text <- tolower(text)
  text <- str_remove_all(text, "http\\S+|www\\S+")
  text <- str_replace_all(text, "[^a-z\\s]", " ")
  text <- str_squish(text)
  return(text)
}

cat("Cleaning reviews... please wait\n")
df$clean_review <- sapply(df$review, clean_text)
cat("Done! ✅\n")

cat("BEFORE:\n", df$clean_review[1], "\n\n")

cat("Lemmatizing... please wait\n")
df_processed <- df %>%
  select(clean_review, sentiment) %>%
  mutate(doc_id = row_number()) %>%
  unnest_tokens(word, clean_review) %>%
  anti_join(stop_words, by = "word") %>%
  mutate(word = lemmatize_words(word)) %>%
  filter(nchar(word) > 2) %>%
  group_by(doc_id, sentiment) %>%
  summarise(clean_text = paste(word, collapse = " "),
            .groups = "drop")
cat("Done! ✅\n")

cat("AFTER:\n", df_processed$clean_text[1], "\n\n")
table(df_processed$sentiment)

# ============================================
# STEP 5: FEATURE EXTRACTION
# ============================================
set.seed(42)
train_index <- sample(1:nrow(df_processed),
                      size = 0.8 * nrow(df_processed))
train_data <- df_processed[train_index, ]
test_data  <- df_processed[-train_index, ]

cat("Training reviews:", nrow(train_data), "\n")
cat("Testing reviews:", nrow(test_data), "\n")
table(train_data$sentiment)
table(test_data$sentiment)

train_iterator <- itoken(train_data$clean_text,
                         tokenizer = word_tokenizer,
                         progressbar = TRUE)
vocab <- create_vocabulary(train_iterator)
cat("Total unique words:", nrow(vocab), "\n")

vocab_pruned <- prune_vocabulary(vocab,
                                 term_count_min = 10,
                                 doc_proportion_max = 0.95)
cat("Words after pruning:", nrow(vocab_pruned), "\n")

vectorizer <- vocab_vectorizer(vocab_pruned)
dtm_train <- create_dtm(train_iterator, vectorizer)
tfidf <- TfIdf$new()
dtm_train_tfidf <- fit_transform(dtm_train, tfidf)

test_iterator <- itoken(test_data$clean_text,
                        tokenizer = word_tokenizer,
                        progressbar = TRUE)
dtm_test <- create_dtm(test_iterator, vectorizer)
dtm_test_tfidf <- transform(dtm_test, tfidf)

cat("Train matrix:", dim(dtm_train_tfidf), "\n")
cat("Test matrix:", dim(dtm_test_tfidf), "\n")

sparsity <- 1 - (nnzero(dtm_train_tfidf) /
                   (nrow(dtm_train_tfidf) * ncol(dtm_train_tfidf)))
cat("Matrix sparsity:", round(sparsity * 100, 2), "%\n")

# ============================================
# STEP 6: BUILD NAIVE BAYES MODEL
# ============================================
train_labels <- as.factor(train_data$sentiment)
test_labels  <- as.factor(test_data$sentiment)

train_dfm <- as.dfm(dtm_train_tfidf)
test_dfm  <- as.dfm(dtm_test_tfidf)

cat("Training model...\n")
nb_model <- textmodel_nb(x = train_dfm,
                         y = train_labels,
                         smooth = 1,
                         prior = "uniform")
cat("Model trained! ✅\n")
summary(nb_model)

predictions <- predict(nb_model,
                       newdata = test_dfm,
                       type = "class")
quick_accuracy <- mean(predictions == test_labels)
cat("Quick Accuracy:", round(quick_accuracy * 100, 2), "%\n")
table(predictions)
table(test_labels)

# ============================================
# STEP 7: EVALUATION
# ============================================
conf_matrix <- confusionMatrix(predictions, test_labels)
print(conf_matrix)

# FIX 2: Extract metrics BEFORE using them
accuracy    <- conf_matrix$overall["Accuracy"]
precision   <- conf_matrix$byClass["Precision"]
recall      <- conf_matrix$byClass["Recall"]
f1          <- conf_matrix$byClass["F1"]
specificity <- conf_matrix$byClass["Specificity"]

cat("╔══════════════════════════════════════╗\n")
cat("║     MODEL PERFORMANCE METRICS        ║\n")
cat("╠══════════════════════════════════════╣\n")
cat("║ Accuracy   :", round(accuracy * 100, 2), "%\n")
cat("║ Precision  :", round(precision * 100, 2), "%\n")
cat("║ Recall     :", round(recall * 100, 2), "%\n")
cat("║ F1 Score   :", round(f1 * 100, 2), "%\n")
cat("║ Specificity:", round(specificity * 100, 2), "%\n")
cat("╚══════════════════════════════════════╝\n")

# Confusion matrix heatmap
conf_df <- as.data.frame(conf_matrix$table)
ggplot(conf_df, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", size = 1.2) +
  geom_text(aes(label = Freq), size = 8,
            fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#2196F3", high = "#1a237e") +
  labs(title = "Confusion Matrix — Naive Bayes Sentiment Analysis",
       subtitle = "IMDB Movie Reviews | 9,917 Test Reviews",
       x = "Actual Sentiment", y = "Predicted Sentiment",
       fill = "Count") +
  scale_x_discrete(labels = c("0" = "Negative", "1" = "Positive")) +
  scale_y_discrete(labels = c("0" = "Negative", "1" = "Positive")) +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold", size = 16),
        axis.text = element_text(size = 13, face = "bold"))

# Metrics bar chart
metrics_df <- data.frame(
  Metric = c("Accuracy", "Precision", "Recall", "F1 Score", "Specificity"),
  Score = c(
    round(as.numeric(accuracy) * 100, 2),
    round(as.numeric(precision) * 100, 2),
    round(as.numeric(recall) * 100, 2),
    round(as.numeric(f1) * 100, 2),
    round(as.numeric(specificity) * 100, 2)
  )
)
ggplot(metrics_df, aes(x = reorder(Metric, Score),
                       y = Score, fill = Metric)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_text(aes(label = paste0(Score, "%")),
            hjust = -0.2, size = 5, fontface = "bold") +
  coord_flip() +
  scale_fill_manual(values = c("#1a237e", "#1565C0", "#1976D2",
                               "#1E88E5", "#42A5F5")) +
  scale_y_continuous(limits = c(0, 105)) +
  labs(title = "Model Performance Metrics",
       subtitle = "Naive Bayes | IMDB Sentiment Analysis",
       x = "", y = "Score (%)") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", size = 16),
        axis.text = element_text(size = 12))

# ROC Curve
predictions_prob <- predict(nb_model,
                            newdata = test_dfm,
                            type = "probability")
roc_curve <- roc(response = as.numeric(as.character(test_labels)),
                 predictor = predictions_prob[, "1"])
plot(roc_curve, col = "#1a237e", lwd = 3,
     main = paste("ROC Curve — AUC:", round(auc(roc_curve), 4)),
     xlab = "False Positive Rate (1 - Specificity)",
     ylab = "True Positive Rate (Sensitivity)")
abline(a = 0, b = 1, lty = 2, col = "red", lwd = 2)
legend("bottomright",
       legend = paste("AUC =", round(auc(roc_curve), 4)),
       col = "#1a237e", lwd = 3, cex = 1.2)
cat("AUC Score:", round(auc(roc_curve), 4), "\n")

# ============================================
# STEP 8: TOP PREDICTIVE WORDS
# ============================================
word_probs_df <- as.data.frame(t(nb_model$param))
word_probs_df$word <- rownames(word_probs_df)
colnames(word_probs_df) <- c("prob_negative", "prob_positive", "word")
word_probs_df$ratio <- log(word_probs_df$prob_positive /
                             word_probs_df$prob_negative)

top_positive <- word_probs_df %>% arrange(desc(ratio)) %>% head(20)
top_negative <- word_probs_df %>% arrange(ratio) %>% head(20)

cat("TOP 20 POSITIVE WORDS:\n")
print(top_positive[, c("word", "ratio")])
cat("\nTOP 20 NEGATIVE WORDS:\n")
print(top_negative[, c("word", "ratio")])

# Combine top positive and negative words
top_words <- rbind(
  top_positive %>% mutate(sentiment = "Positive"),
  top_negative %>% mutate(sentiment = "Negative")
)

# Plot — Diverging bar chart
ggplot(top_words, aes(x = reorder(word, ratio), 
                      y = ratio, 
                      fill = sentiment)) +
  geom_col(width = 0.7, show.legend = TRUE) +
  geom_text(aes(label = word,
                hjust = ifelse(ratio > 0, -0.1, 1.1)),
            size = 3.5, fontface = "bold") +
  coord_flip() +
  scale_fill_manual(values = c("Negative" = "#FF6B6B",
                               "Positive" = "#51CF66")) +
  scale_y_continuous(limits = c(-3.5, 3.5)) +
  labs(title = "Most Predictive Words for Sentiment",
       subtitle = "Log probability ratio: Positive vs Negative",
       x = "", y = "Log Probability Ratio",
       fill = "Sentiment") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", size = 16),
        axis.text.y = element_blank(),  # words shown as labels
        axis.ticks.y = element_blank(),
        panel.grid.major.y = element_blank(),
        legend.position = "top")



# POSITIVE words chart
ggplot(top_positive, aes(x = reorder(word, ratio), 
                         y = ratio)) +
  geom_col(fill = "#51CF66", width = 0.7) +
  geom_text(aes(label = round(ratio, 3)), 
            hjust = -0.2, size = 4, fontface = "bold",
            color = "#2d6a4f") +
  coord_flip() +
  scale_y_continuous(limits = c(0, max(top_positive$ratio) * 1.3)) +
  labs(title = "Top 20 Words Predicting POSITIVE Reviews",
       subtitle = "Higher ratio = stronger positive signal",
       x = "", y = "Log Probability Ratio") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", size = 15,
                                  color = "#2d6a4f"),
        axis.text.y = element_text(size = 11, face = "bold"))

# NEGATIVE words chart
ggplot(top_negative, aes(x = reorder(word, -ratio), 
                         y = abs(ratio))) +
  geom_col(fill = "#FF6B6B", width = 0.7) +
  geom_text(aes(label = round(abs(ratio), 3)), 
            hjust = -0.2, size = 4, fontface = "bold",
            color = "#c1121f") +
  coord_flip() +
  scale_y_continuous(limits = c(0, max(abs(top_negative$ratio)) * 1.3)) +
  labs(title = "Top 20 Words Predicting NEGATIVE Reviews",
       subtitle = "Higher ratio = stronger negative signal",
       x = "", y = "Absolute Log Probability Ratio") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", size = 15,
                                  color = "#c1121f"),
        axis.text.y = element_text(size = 11, face = "bold"))



# Positive predictive word cloud
set.seed(42)
par(mar = c(0,0,2,0))
wordcloud(words = top_positive$word,
          freq = exp(top_positive$ratio),
          min.freq = 1,
          max.words = 50,
          colors = brewer.pal(9, "Greens"),
          random.order = FALSE,
          scale = c(3, 0.5))
title("Most Predictive Positive Words", cex.main = 1.3)

dev.off()

# Negative predictive word cloud
set.seed(42)
par(mar = c(0,0,2,0))
wordcloud(words = top_negative$word,
          freq = exp(abs(top_negative$ratio)),
          min.freq = 1,
          max.words = 50,
          colors = brewer.pal(9, "Reds"),
          random.order = FALSE,
          scale = c(3, 0.5))
title("Most Predictive Negative Words", cex.main = 1.3)











predict_sentiment <- function(review_text) {
  
  # Step 1: Clean the text (same pipeline as training)
  cleaned <- clean_text(review_text)
  
  # Step 2: Remove stopwords + lemmatize
  cleaned_df <- tibble(text = cleaned) %>%
    unnest_tokens(word, text) %>%
    anti_join(stop_words, by = "word") %>%
    mutate(word = lemmatize_words(word)) %>%
    filter(nchar(word) > 2) %>%
    summarise(clean_text = paste(word, collapse = " "))
  
  # Step 3: Convert to TF-IDF using SAME vectorizer
  new_iterator <- itoken(cleaned_df$clean_text,
                         tokenizer = word_tokenizer,
                         progressbar = FALSE)
  new_dtm <- create_dtm(new_iterator, vectorizer)
  new_tfidf <- transform(new_dtm, tfidf)
  new_dfm <- as.dfm(new_tfidf)
  
  # Step 4: Predict
  pred_class <- predict(nb_model, newdata = new_dfm, 
                        type = "class")
  pred_prob  <- predict(nb_model, newdata = new_dfm, 
                        type = "probability")
  
  # Step 5: Get influential words
  words_used <- unlist(strsplit(cleaned_df$clean_text, " "))
  word_influences <- word_probs_df %>%
    filter(word %in% words_used) %>%
    arrange(desc(abs(ratio))) %>%
    head(5)
  
  # Step 6: Display results beautifully
  sentiment_label <- ifelse(as.character(pred_class) == "1", 
                            "POSITIVE 😊", "NEGATIVE 😞")
  confidence <- ifelse(as.character(pred_class) == "1",
                       pred_prob[, "1"], pred_prob[, "0"])
  
  cat("\n╔══════════════════════════════════════════╗\n")
  cat("║         SENTIMENT ANALYSIS RESULT        ║\n")
  cat("╠══════════════════════════════════════════╣\n")
  cat("║ Sentiment  :", sentiment_label, "\n")
  cat("║ Confidence :", round(confidence * 100, 2), "%\n")
  cat("║ Positive % :", round(pred_prob[, "1"] * 100, 2), "%\n")
  cat("║ Negative % :", round(pred_prob[, "0"] * 100, 2), "%\n")
  cat("╠══════════════════════════════════════════╣\n")
  cat("║ TOP INFLUENTIAL WORDS:\n")
  for(i in 1:min(5, nrow(word_influences))) {
    direction <- ifelse(word_influences$ratio[i] > 0, 
                        "→ POSITIVE", "→ NEGATIVE")
    cat("║  •", word_influences$word[i], 
        direction, "\n")
  }
  cat("╚══════════════════════════════════════════╝\n")
  
  # Return results invisibly for further use
  invisible(list(
    sentiment = as.character(pred_class),
    confidence = round(confidence * 100, 2),
    prob_positive = round(pred_prob[, "1"] * 100, 2),
    prob_negative = round(pred_prob[, "0"] * 100, 2)
  ))
}



# ============================================
# TEST 1: Obviously Positive Review
# ============================================
predict_sentiment("This movie was absolutely brilliant! 
  The acting was superb, the story was deeply moving, 
  and I was completely captivated from start to finish. 
  One of the best films I have ever seen. 
  A true masterpiece of cinema!")

# ============================================
# TEST 2: Obviously Negative Review  
# ============================================
predict_sentiment("This was a complete waste of time and money. 
  Terrible acting, horrible plot, and the worst 
  directing I have ever seen. Absolutely awful 
  from beginning to end. I walked out halfway through. 
  Do not watch this garbage!")

# ============================================
# TEST 3: Mixed/Subtle Review (harder for model)
# ============================================
predict_sentiment("The cinematography was stunning and the 
  lead actor gave a decent performance. However, 
  the plot was confusing and the ending was disappointing. 
  Some good moments but overall felt incomplete.")

# ============================================
# TEST 4: Your Own Review! Try anything!
# ============================================
predict_sentiment("In a world that often feels chaotic, The Sunshine Project arrives not just as a movie, but as a necessary tonic—a dazzling, feel-good masterpiece that proves cinema can still be a pure, unadulterated joy.
Directed with limitless creativity and undeniable heart, this film tells a story that is at once deeply heartwarming and effortlessly funny. The characters are drawn with incredible warmth, engaging the audience immediately. The acting is nothing short of phenomenal, featuring a lead performance that is both charismatic and endearing.
What makes The Sunshine Project truly exceptional is its perfect blend of visual wonder and emotional depth. Every frame is saturated with color and warmth, evoking a dream-like atmosphere that makes you want to live inside the screen. The dialogue is sharp and witty, but never at the expense of the film's big, soppy, optimistic heart.
Even in its quieter moments, the film offers profound, relatable, and comforting reflections on humanity and kindness, turning what could have been a simple story into a rich, uplifting experience.
Verdict: Do not miss this one. If you want to feel better about the world and leave the theater with a beaming smile, The Sunshine Project is the movie for you. It is, quite simply, perfect.")


# 🤔 Why batch prediction?
# Test multiple reviews at once and visualize
# confidence scores — great for LinkedIn screenshot!

test_reviews <- c(
  "Absolutely brilliant masterpiece, loved every moment!",
  "Terrible waste of time, worst movie ever made",
  "Great performances but weak storyline overall",
  "Boring and predictable, fell asleep halfway through",
  "Wonderfully crafted film with outstanding acting",
  "Poorly written script with amateur direction",
  "An unforgettable cinematic experience, truly superb",
  "Dreadful film, complete disappointment from start"
)

# Run predictions on all reviews
results <- lapply(test_reviews, function(review) {
  
  cleaned <- clean_text(review)
  cleaned_df <- tibble(text = cleaned) %>%
    unnest_tokens(word, text) %>%
    anti_join(stop_words, by = "word") %>%
    mutate(word = lemmatize_words(word)) %>%
    filter(nchar(word) > 2) %>%
    summarise(clean_text = paste(word, collapse = " "))
  
  new_iterator <- itoken(cleaned_df$clean_text,
                         tokenizer = word_tokenizer,
                         progressbar = FALSE)
  new_dtm   <- create_dtm(new_iterator, vectorizer)
  new_tfidf <- transform(new_dtm, tfidf)
  new_dfm   <- as.dfm(new_tfidf)
  
  pred_class <- predict(nb_model, newdata = new_dfm, 
                        type = "class")
  pred_prob  <- predict(nb_model, newdata = new_dfm, 
                        type = "probability")
  
  data.frame(
    review = substr(review, 1, 40),  # First 40 chars
    sentiment = ifelse(as.character(pred_class) == "1",
                       "Positive", "Negative"),
    confidence = ifelse(as.character(pred_class) == "1",
                        round(pred_prob[,"1"] * 100, 1),
                        round(pred_prob[,"0"] * 100, 1))
  )
})

# Combine results
results_df <- do.call(rbind, results)
print(results_df)

# Visualize — Beautiful Bar Chart
ggplot(results_df, 
       aes(x = reorder(review, confidence),
           y = confidence,
           fill = sentiment)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = paste0(confidence, "%")),
            hjust = -0.1, size = 4, fontface = "bold") +
  coord_flip() +
  scale_fill_manual(values = c("Negative" = "#FF6B6B",
                               "Positive" = "#51CF66")) +
  scale_y_continuous(limits = c(0, 115)) +
  labs(title = "Live Sentiment Predictions",
       subtitle = "Naive Bayes Model | IMDB Trained",
       x = "Review (first 40 chars)",
       y = "Confidence Score (%)",
       fill = "Predicted\nSentiment") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold", size = 15),
        axis.text.y = element_text(size = 9))

# 🎬 Try these famous movie quotes and see what model predicts!

famous_reviews <- list(
  titanic = "A visually stunning epic romance that 
             breaks your heart beautifully",
  
  godfather = "A masterpiece of cinema. Marlon Brando 
               delivers the performance of a lifetime",
  
  batman = "Dark, gritty and absolutely brilliant. 
            Heath Ledger is unforgettable as the Joker",
  
  sharknado = "Ridiculous, terrible, unwatchable garbage. 
               One of the worst films ever produced"
)

cat("🎬 PREDICTING FAMOUS MOVIE REVIEWS:\n\n")
for(movie in names(famous_reviews)) {
  cat("Movie:", toupper(movie), "\n")
  predict_sentiment(famous_reviews[[movie]])
  cat("\n")
}
