cat(">> Loading dependencies\n")
library(anndataR, warn.conflicts = FALSE)
requireNamespace("SingleR", quietly = TRUE)
library(Matrix, warn.conflicts = FALSE)

## VIASH START
par <- list(
  input_train = "resources_test/task_label_projection/cxg_immune_cell_atlas/train.anndata.zarr",
  input_test = "resources_test/task_label_projection/cxg_immune_cell_atlas/test.anndata.zarr",
  output = "output.anndata.zarr"
)
meta <- list(
  name = "singler"
)
## VIASH END

cat(">> Load input data\n")
input_train <- read_zarr(par$input_train)
input_test <- read_zarr(par$input_test)

test_mat <- t(input_test$layers[["normalized"]])
if (inherits(test_mat, "dgRMatrix")) {
  test_mat <- as(test_mat, "CsparseMatrix")
}

train_mat <- t(input_train$layers[["normalized"]])
if (inherits(train_mat, "dgRMatrix")) {
  train_mat <- as(train_mat, "CsparseMatrix")
}

cat(">> Run method\n")
pred <- SingleR::SingleR(
  test = test_mat,
  ref = train_mat,
  labels = input_train$obs$label
)

cat(">> Create output data\n")
output <- AnnData(
  obs = data.frame(
    row.names = input_test$obs_names,
    label_pred = pred$labels
  ),
  uns = list(
    method_id = meta$name,
    dataset_id = input_test$uns[["dataset_id"]],
    normalization_id = input_test$uns[["normalization_id"]]
  )
)

cat(">> Write output to file\n")
# anndataR::write_zarr() writes the strings in uns so that Python reads them back as
# "['x']" (scverse/anndataR#608), so write h5ad and convert it with Python anndata
tmp_h5ad <- tempfile(fileext = ".h5ad")
output$write_h5ad(tmp_h5ad)
status <- system2("python3", c(
  "-c", shQuote("import sys, anndata as ad; ad.read_h5ad(sys.argv[1]).write_zarr(sys.argv[2])"),
  shQuote(tmp_h5ad), shQuote(par$output)
))
if (status != 0) {
  stop("Converting the output to zarr failed")
}
