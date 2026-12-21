args <- commandArgs(trailingOnly=TRUE)
target <- as.integer(args[[1]])
options(timeout=300, Ncpus=4, repos=c(CRAN="https://cloud.r-project.org"))
packages <- switch(target,
    c("gamlss.mx","gamlss2","flexmix","numDeriv","jsonlite"),
    "flexCountReg", "brms")
if (target==1) options(repos=c(gamlss="https://gamlss-dev.r-universe.dev",getOption("repos")))
lib <- Sys.getenv("R_LIBS")
dir <- file.path(getwd(),"downloads",target)
dir.create(dir,recursive=TRUE,showWarnings=FALSE)
print(.libPaths())
missing <- packages[!vapply(packages,requireNamespace,logical(1),quietly=TRUE)]
if (length(missing))
    install.packages(missing,lib=lib,destdir=dir,dependencies=NA,INSTALL_opts="--no-multiarch")
for (p in packages) {
    stopifnot(requireNamespace(p,quietly=FALSE))
    message(p,": ",packageVersion(p))
}
print(sessionInfo())
