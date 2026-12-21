# Fresh network on each data set. No tuning on test outcomes or CPU comparisons.
suppressPackageStartupMessages(library(mixdistreg))
args <- commandArgs(trailingOnly=TRUE)
p <- ~1+x1+x2+x3+x4
families <- list(c("normal","student_t_ls"),c("gamma","log_normal"),
                 c("poisson","negbinom"))
# Gamma shape is constant and log rate is linear, hence log mean is also linear.
forms <- list(list(m1=p,s1=~1,nu=~1,m2=p,s2=~1),
              list(a=~1,rate=p,m2=p,s2=~1),list(m1=p,size=~1,logodds=p))
# tfprobability 0.15.2 passes an obsolete Poisson keyword to TFP 0.23.
# Keep the adapter local to this constructor, without changing package files.
count_constructor <- function() {
    tfp <- reticulate::import("tensorflow_probability",convert=FALSE)
    factory <- getFromNamespace("family_to_tfd","deepregression")
    dispatch <- function(family) {
        if (family=="poisson") return(function(rate) tfp$distributions$Poisson(rate=rate))
        factory(family)
    }
    # TFP NB with constant size and regression log odds has log mean
    # log(size) + log odds. The intercept absorbs the constant.
    tf <- tensorflow::tf
    y <- tf$constant(as.numeric(0:12),dtype=tf$float32)
    po <- dispatch("poisson")(tf$constant(3.0))
    nb <- dispatch("negbinom")(tf$constant(2.0),tf$constant(0.6))
    stopifnot(max(abs(as.numeric(as.array(po$log_prob(y)))-dpois(0:12,3,log=TRUE)))<1e-5,
              max(abs(as.numeric(as.array(nb$log_prob(y)))-dnbinom(0:12,size=2,mu=3,log=TRUE)))<1e-5)
    maker <- getFromNamespace("gen_mix_dist_maker","mixdistreg")
    environment(maker) <- list2env(list(family_to_tfd=dispatch),parent=environment(maker))
    create <- mixdistreg::mixdistreg
    environment(create) <- list2env(list(gen_mix_dist_maker=maker),parent=environment(create))
    create
}
one <- function(folder,i,seed,epochs) {
    keras::k_clear_session()
    set.seed(seed)
    tensorflow::tf$keras$utils$set_random_seed(as.integer(seed))
    d <- read.csv(file.path(folder,"train.csv"))
    test <- read.csv(file.path(folder,"test.csv"))
    d$y <- as.numeric(d$y)
    test$y <- as.numeric(test$y)
    transform <- lapply(families[[i]],getFromNamespace("family_to_trafo","deepregression"))
    if (i==1) transform[[2]][[1]] <- function(x) tensorflow::tf$exp(x)+2
    create <- if (i==3) count_constructor() else mixdistreg::mixdistreg
    m <- create(y=d$y,data=d[-1],families=families[[i]],
                     list_of_formulas=forms[[i]],formula_mixture=~1,
                     trafos_each_param=transform,
                     optimizer=keras::optimizer_adam(learning_rate=0.01))
    history <- keras::fit(m,epochs=epochs,batch_size=64L,validation_split=0,
                          early_stopping=FALSE,verbose=FALSE,view_metrics=FALSE)
    score <- function(z) {
        v <- deepregression::log_score(m,data=z[-1],this_y=as.matrix(as.numeric(z$y)),
                                       ind_fun=identity)
        stopifnot(length(v)==nrow(z),all(is.finite(v)))
        mean(v)
    }
    train <- score(d)
    list(seed=seed,epochs=epochs,train=train,score=score(test),passed=TRUE)
}
runs <- as.integer(args[2])
for (i in 1:3) {
    for (j in seq_len(runs)) {
        folder <- file.path(args[1],"study",sprintf("%02d-%02d",c(7,27,47)[i],j-1L))
        result <- tryCatch(one(folder,i,721000+100*i+j,if (runs==1) 3L else 500L),
                           error=function(e) list(passed=FALSE,error=conditionMessage(e)))
        file <- if (runs==1) "md_pilot.json" else "md.json"
        jsonlite::write_json(result,file.path(folder,file),auto_unbox=TRUE,digits=16)
        message(folder,"  ",result$score,"  ",result$passed,"  ",result$error)
        if (runs==1 && !result$passed) stop("Prediction smoke test failed")
    }
}
print(sessionInfo())
