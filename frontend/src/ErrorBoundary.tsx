import {Component,type ErrorInfo,type ReactNode} from 'react';

interface Props{
 children:ReactNode;
 onReset?:()=>void;
}

interface State{
 error:Error|null;
}

export class ErrorBoundary extends Component<Props,State>{
 state:State={error:null};

 static getDerivedStateFromError(error:Error):State{
  return {error};
 }

 componentDidCatch(error:Error,info:ErrorInfo){
  console.error('FINOS workstation render error',error,info.componentStack);
 }

 render(){
  if(this.state.error){
   return <section className="panel wide error-boundary" role="alert">
    <header><h2>Workspace render error</h2><small>Recovered safely</small></header>
    <div className="error-boundary-body">
     <p>{this.state.error.message||'An unexpected rendering error occurred.'}</p>
     <button type="button" onClick={()=>{
      this.setState({error:null});
      this.props.onReset?.();
     }}>Reset view</button>
    </div>
   </section>;
  }
  return this.props.children;
 }
}
