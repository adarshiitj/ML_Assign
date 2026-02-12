import argparse
from pyspark.ml.feature import HashingTF, IDF, Normalizer, StopWordsRemover
from pyspark.sql import SparkSession, functions as F, types as T


def get_spark():
    return SparkSession.builder.appName("CSL7110_Assignment_1").getOrCreate()


def load_books(spark, data_dir):
    df = spark.read.text(f"{data_dir}/*.txt")
    df = df.withColumnRenamed("value", "text")
    df = df.withColumn("file_name", F.element_at(F.split(F.input_file_name(), "/"), -1))
    return df.select("file_name", "text")


def get_metadata(books_df):

    title = F.regexp_extract(books_df.text, r"(?im)^Title:\s*(.+)$", 1)
    rel_date = F.regexp_extract(books_df.text, r"(?im)^Release Date:\s*([^\n\[]+)", 1)
    lang = F.regexp_extract(books_df.text, r"(?im)^Language:\s*([^\n]+)", 1)
    enc = F.regexp_extract(books_df.text, r"(?im)^Character set encoding:\s*([^\n]+)", 1)
    auth = F.regexp_extract(books_df.text, r"(?im)^Author:\s*(.+)$", 1)

    meta = books_df.select(
        "file_name", "text",
        F.when(F.length(F.trim(title)) > 0, F.trim(title)).alias("title"),
        F.when(F.length(F.trim(rel_date)) > 0, F.trim(rel_date)).alias("release_date"),
        F.when(F.length(F.trim(lang)) > 0, F.trim(lang)).alias("language"),
        F.when(F.length(F.trim(enc)) > 0, F.trim(enc)).alias("encoding"),
        F.when(F.length(F.trim(auth)) > 0, F.trim(auth)).alias("author"),
    )

   
    yr = F.regexp_extract(F.coalesce(F.col("release_date"), F.lit("")), r"(1[6-9]\d{2}|20\d{2})", 1)
    meta = meta.withColumn("release_year", F.when(F.length(yr) > 0, yr.cast("int")))
    return meta


def analyze_metadata(meta_df):
    by_year = meta_df.where(F.col("release_year").isNotNull()) \
        .groupBy("release_year").count().orderBy("release_year")

    common_lang = meta_df.where(F.col("language").isNotNull()) \
        .groupBy("language").count().orderBy(F.desc("count")).limit(1)

    avg_tlen = meta_df.select(F.avg(F.length("title")).alias("avg_title_len"))
    return by_year, common_lang, avg_tlen


def clean_text(df):
    
    body_re = r"(?is)\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*(.*?)\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*"
    extracted = F.regexp_extract(F.col("text"), body_re, 1)
    body = F.when(F.length(extracted) > 0, extracted).otherwise(F.col("text"))

    df2 = df.select("file_name", body.alias("body"))
    df2 = df2.withColumn("body", F.lower(F.col("body")))
    df2 = df2.withColumn("body", F.regexp_replace(F.col("body"), r"[^a-z0-9\s]", " "))
    df2 = df2.withColumn("tokens", F.split(F.regexp_replace(F.col("body"), r"\s+", " "), " "))
    df2 = df2.withColumn("tokens", F.expr("filter(tokens, x -> x is not null and x != '' and length(x) > 1)"))

    sw = StopWordsRemover(inputCol="tokens", outputCol="clean_tokens")
    return sw.transform(df2).select("file_name", "clean_tokens")


def compute_tfidf_similarity(tok_df, target="10.txt"):
    htf = HashingTF(inputCol="clean_tokens", outputCol="tf", numFeatures=1 << 18)
    tf_df = htf.transform(tok_df)

    idf_m = IDF(inputCol="tf", outputCol="tfidf").fit(tf_df)
    tfidf_df = idf_m.transform(tf_df).select("file_name", "tfidf")

    norm = Normalizer(inputCol="tfidf", outputCol="norm_vec", p=2.0)
    norm_df = norm.transform(tfidf_df).select("file_name", "norm_vec")

    cos_udf = F.udf(lambda a, b: float(a.dot(b)), T.DoubleType())


    pairs = norm_df.alias("a").join(norm_df.alias("b"), F.col("a.file_name") < F.col("b.file_name"))
    pairs = pairs.select(
        F.col("a.file_name").alias("book_a"),
        F.col("b.file_name").alias("book_b"),
        cos_udf(F.col("a.norm_vec"), F.col("b.norm_vec")).alias("cos_sim"),
    ).orderBy(F.desc("cos_sim"))

  
    top5 = pairs.where((F.col("book_a") == target) | (F.col("book_b") == target))
    top5 = top5.withColumn("other", F.when(F.col("book_a") == target, F.col("book_b")).otherwise(F.col("book_a")))
    top5 = top5.select("other", "cos_sim").orderBy(F.desc("cos_sim")).limit(5)

    return tfidf_df, pairs, top5


def influence_network(meta_df, window=5):
    auth = meta_df.where(F.col("author").isNotNull() & F.col("release_year").isNotNull()) \
        .select("author", "release_year").distinct()

    
    cond = (F.col("a.author") != F.col("b.author")) \
        & (F.col("a.release_year") <= F.col("b.release_year")) \
        & ((F.col("b.release_year") - F.col("a.release_year")) <= window)
    edges = auth.alias("a").join(auth.alias("b"), cond) \
        .select(F.col("a.author").alias("from"), F.col("b.author").alias("to")).distinct()

    out_deg = edges.groupBy("from").count().withColumnRenamed("count", "out_deg")
    in_deg = edges.groupBy("to").count().withColumnRenamed("count", "in_deg")
    return edges, in_deg.orderBy(F.desc("in_deg")).limit(5), out_deg.orderBy(F.desc("out_deg")).limit(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--target-book", default="10.txt")
    parser.add_argument("--influence-window", type=int, default=5)
    parser.add_argument("--output-dir", default="spark_outputs")
    args = parser.parse_args()

    spark = get_spark()
    books_df = load_books(spark, args.data_dir)

    meta_df = get_metadata(books_df)
    by_year, common_lang, avg_tlen = analyze_metadata(meta_df)

    tok_df = clean_text(meta_df)
    tfidf_df, pairs, top5 = compute_tfidf_similarity(tok_df, args.target_book)

    edges, top_in, top_out = influence_network(meta_df, args.influence_window)

    
    out = args.output_dir
    meta_df.write.mode("overwrite").parquet(f"{out}/metadata")
    by_year.write.mode("overwrite").csv(f"{out}/books_per_year", header=True)
    common_lang.write.mode("overwrite").csv(f"{out}/most_common_language", header=True)
    avg_tlen.write.mode("overwrite").csv(f"{out}/avg_title_length", header=True)
    tfidf_df.write.mode("overwrite").parquet(f"{out}/tfidf_vectors")
    pairs.write.mode("overwrite").csv(f"{out}/pairwise_similarity", header=True)
    top5.write.mode("overwrite").csv(f"{out}/top5_for_target", header=True)
    edges.write.mode("overwrite").csv(f"{out}/author_edges", header=True)
    top_in.write.mode("overwrite").csv(f"{out}/top_in_degree", header=True)
    top_out.write.mode("overwrite").csv(f"{out}/top_out_degree", header=True)

    print("Most common language:")
    common_lang.show(truncate=False)
    print("Avg title length:")
    avg_tlen.show(truncate=False)
    print(f"Top 5 similar to {args.target_book}:")
    top5.show(truncate=False)
    print("Top 5 in-degree:")
    top_in.show(truncate=False)
    print("Top 5 out-degree:")
    top_out.show(truncate=False)

    spark.stop()
