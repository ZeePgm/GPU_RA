#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t cancelled;
static void stop(int signal_number) { (void)signal_number; cancelled=1; }

static void stop_children(void) {
    char filename[128];
    snprintf(filename,sizeof(filename),"/proc/self/task/%ld/children",(long)getpid());
    FILE *children=fopen(filename,"r");
    if (!children) return;
    long pid;
    while (fscanf(children,"%ld",&pid)==1) if (pid>0) kill((pid_t)pid,SIGKILL);
    fclose(children);
}

int main(int argc,char **argv) {
    if (argc<6 || prctl(PR_SET_CHILD_SUBREAPER,1)<0) return 2;
    struct sigaction action={0};
    action.sa_handler=stop;
    sigaction(SIGTERM,&action,NULL); sigaction(SIGINT,&action,NULL); sigaction(SIGHUP,&action,NULL);
    pid_t parent=getppid();
    if (prctl(PR_SET_PDEATHSIG,SIGTERM)<0 || getppid()!=parent) return 2;
    pid_t main_pid=fork();
    if (main_pid<0) return 2;
    if (main_pid==0) {
        struct sigaction normal={0};normal.sa_handler=SIG_DFL;
        sigaction(SIGTERM,&normal,NULL);sigaction(SIGINT,&normal,NULL);sigaction(SIGHUP,&normal,NULL);
        if (setsid()<0) _exit(126);
        int out=open(argv[2],O_WRONLY|O_CREAT|O_EXCL,0600);
        int err=open(argv[3],O_WRONLY|O_CREAT|O_EXCL,0600);
        if(out<0 || err<0 || dup2(out,STDOUT_FILENO)<0 || dup2(err,STDERR_FILENO)<0) _exit(126);
        close(out);close(err);
        execv(argv[5],argv+5);perror("execv");_exit(127);
    }
    unsigned reaped=0;
    int exit_code=1,observed=0;
    for (;;) {
        if (access(argv[4],F_OK)==0) cancelled=1;
        if (cancelled) { kill(-main_pid,SIGKILL); stop_children(); }
        int status;
        pid_t pid=waitpid(-1,&status,WNOHANG);
        if (pid>0) {
            ++reaped;
            if (pid==main_pid) {
                observed=1;
                exit_code=WIFEXITED(status)?WEXITSTATUS(status):128+WTERMSIG(status);
            }
            continue;
        }
        if (pid<0) {
            if (errno==ECHILD) break;
            if (errno==EINTR) continue;
            return 2;
        }
        struct timespec wait={0,20000000};
        nanosleep(&wait,NULL);
    }
    if (!observed) return 2;
    FILE *receipt=fopen(argv[1],"wx");
    if (!receipt) return 2;
    fprintf(receipt,"{\"process_id\":%ld,\"processes_reaped\":%u,\"active_processes_at_end\":0,"
            "\"launched\":true,\"drain_confirmed\":true,\"cancelled\":%s,\"exit_code\":%d}\n",
            (long)main_pid,reaped,cancelled?"true":"false",exit_code);
    return fclose(receipt)==0?0:2;
}
