#include <cassert>

#include "FileUtil.h"
#include "CommandCaller.h"
#include "Util.h"
#include "Debug.h"
#include "Parameters.h"

#include "easylin8clust.sh.h"

extern void setEasyLinclustDefaults(Parameters *p);
extern void setEasyLinclustMustPassAlong(Parameters *p);
extern void setLinclustWorkflowDefaults(Parameters *p);

int easylin8clust(int argc, const char **argv, const Command &command) {
    Parameters &par = Parameters::getInstance();
    for (size_t i = 0; i < par.createdb.size(); i++) {
        par.createdb[i]->addCategory(MMseqsParameter::COMMAND_EXPERT);
    }
    par.PARAM_THREADS.removeCategory(MMseqsParameter::COMMAND_EXPERT);
    par.PARAM_V.removeCategory(MMseqsParameter::COMMAND_EXPERT);

    setEasyLinclustDefaults(&par);
    setLinclustWorkflowDefaults(&par);
    par.parseParameters(argc, argv, command, false, Parameters::PARSE_VARIADIC, 0);
    setEasyLinclustMustPassAlong(&par);

    std::string tmpDir = par.filenames.back();
    std::string hash = SSTR(par.hashParameter(command.databases, par.filenames, *command.params));
    if (par.reuseLatest) {
        hash = FileUtil::getHashFromSymLink(tmpDir + "/latest");
    }
    tmpDir = FileUtil::createTemporaryDirectory(tmpDir, hash);
    par.filenames.pop_back();

    par.createdbMode = Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH;
    par.printParameters(command.cmd, argc, argv, *command.params);

    CommandCaller cmd;
    cmd.addVariable("TMP_PATH", tmpDir.c_str());
    cmd.addVariable("RESULTS", par.filenames.back().c_str());
    par.filenames.pop_back();
    cmd.addVariable("REMOVE_TMP", par.removeTmpFiles ? "TRUE" : NULL);

    cmd.addVariable("RUNNER", par.nodeRunner.c_str());
    cmd.addVariable("CREATEDB_PAR", par.createParameterString(par.createdb, true).c_str());
    cmd.addVariable("CLUSTER_PAR", par.createParameterString(par.lin8clustworkflow, true).c_str());
    cmd.addVariable("CREATETSV_PAR", par.createParameterString(par.createtsv).c_str());
    cmd.addVariable("RESULT2FLAT_PAR", par.createParameterString(par.result2flat).c_str());
    cmd.addVariable("PRINT_STEPS", (par.verbosity >= Debug::INFO) ? "TRUE" : NULL);
    // the removal of temporary files prints no step
    par.verbosity = std::min(par.verbosity, static_cast<int>(Debug::WARNING));
    cmd.addVariable("VERBOSITY", par.createParameterString(par.onlyverbosity).c_str());

    std::string program = tmpDir + "/easylin8clust.sh";
    FileUtil::writeFile(program, easylin8clust_sh, easylin8clust_sh_len);
    cmd.execProgram(program.c_str(), par.filenames);

    // Should never get here
    assert(false);
    return 0;
}
