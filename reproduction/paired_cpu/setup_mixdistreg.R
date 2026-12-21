lib <- Sys.getenv("R_LIBS")
dir <- file.path(getwd(),"downloads","4")
options(repos=c(CRAN="https://cloud.r-project.org"),timeout=300,Ncpus=2)
p <- c("tensorflow","tfprobability","keras","tfruns","reticulate","dplyr")
missing <- setdiff(p,rownames(installed.packages()))
if (length(missing)) install.packages(missing,lib=lib,destdir=dir)
stopifnot(all(p %in% rownames(installed.packages())))
# Use the TensorFlow-only release of deepregression, not its later Torch backend.
commit <- c(deepregression="e3218777f94c7fda05b0e54ad90dae3a08daf184",
            mixdistreg="207d5e6aa7221680f3c9c1071c5f57226b9dcc25")
for (name in names(commit)) {
    url <- paste0("https://codeload.github.com/neural-structured-additive-learning/",
                  name,"/tar.gz/",commit[[name]])
    path <- file.path(dir,paste0(name,".tar.gz"))
    download.file(url,path,mode="wb")
    install.packages(path,repos=NULL,lib=lib,type="source")
    stopifnot(name %in% rownames(installed.packages(lib.loc=lib)))
}
library(mixdistreg)
print(tensorflow::tf_config())
print(sessionInfo())
