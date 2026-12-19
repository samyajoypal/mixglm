source("reproduction/software/simulation.R")
source("reproduction/software/gamlss2.R")
for (folder in commandArgs(trailingOnly=TRUE)) {
    if (!file.exists(file.path(folder,"R.json"))) run(folder)
    out <- file.path(folder,"rs.json")
    if (!file.exists(out) && file.exists(file.path(folder,"initial.bin"))) {
        cfg <- jsonlite::read_json(file.path(folder,"task.json"))
        res <- tryCatch(fit_one(folder,cfg$name),error=function(e) list(error=conditionMessage(e)))
        jsonlite::write_json(res,out,digits=16,auto_unbox=TRUE)
    }
}
